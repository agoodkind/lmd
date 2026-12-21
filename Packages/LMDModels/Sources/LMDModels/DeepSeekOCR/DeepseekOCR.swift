//
//  DeepseekOCR.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

// MARK: - DeepseekOCRDecoder

final class DeepseekOCRDecoder: Module {
  let model: DeepseekOCRBackbone
  @ModuleInfo(key: "lm_head") var lmHead: Linear

  init(_ config: DeepseekOCRTextConfiguration) {
    model = DeepseekOCRBackbone(config)
    _lmHead.wrappedValue = Linear(config.width, config.vocabulary, bias: false)
  }

  func prefill(_ x: MLXArray, cache: [KVCache], parameters: PrefillParameters) throws
    -> PrepareResult
  {
    let count = x.dim(1)
    let start =
      cache.isEmpty
      ? 0
      : try parameters.forEachChunk(total: count) { range in
        _ = model(x[0..., range, 0...], cache: cache)
        try checkedEval(cache)
      }
    try Task.checkCancellation()
    let hidden = model(x[0..., start..., 0...], cache: cache.isEmpty ? nil : cache)
    let logits = lmHead(hidden[0..., (-1)..., 0...])
    parameters.progress?(count, count)
    return .logits(LMOutput(logits: logits))
  }

  func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    lmHead(model(model.embedding(inputs), cache: cache))
  }

  static func stackExperts(
    in checkpoint: inout ModelCheckpoint,
    expected: [String: [Int]],
    config: DeepseekOCRTextConfiguration,
    model: String
  ) throws {
    for layer in 0..<config.layers where config.routed(layer) {
      let root = "language_model.model.layers.\(layer).mlp."
      for projection in ["gate_proj", "up_proj", "down_proj"] {
        let key = root + "switch_mlp.\(projection).weight"
        guard checkpoint.weights[key] == nil, let shape = expected[key] else { continue }
        let matrices = try (0..<config.experts).map { index in
          let name = root + "experts.\(index).\(projection).weight"
          guard let value = checkpoint.weights.removeValue(forKey: name),
            value.shape == Array(shape.dropFirst()), value.dtype.isFloatingPoint
          else { throw ModelFactoryError.invalidConfiguration("Check \(model) expert \(name).") }
          return value
        }
        checkpoint.weights[key] = stacked(matrices, axis: 0)
      }
    }
  }
}

// MARK: - OCRProjector

private final class OCRProjector: Module {
  @ModuleInfo(key: "layers") var layers: Linear

  init(_ config: DeepseekOCRConfiguration) {
    _layers.wrappedValue = Linear(OCRShape.featureCount * config.clip.width, config.text.width)
  }
}

// MARK: - DeepseekOCR

public final class DeepseekOCR: Module, RecognitionModel, KVCacheDimensionProvider,
  InputOnlyEmbeddingsProviding
{
  public let config: DeepseekOCRConfiguration
  @ModuleInfo(key: "language_model") private var languageModel: DeepseekOCRDecoder
  @ModuleInfo(key: "sam_model") private var samModel: DeepseekOCRSAM
  @ModuleInfo(key: "vision_model") private var visionModel: DeepseekOCRCLIP
  private let projector: OCRProjector
  @ParameterInfo(key: "image_newline") private var imageNewline: MLXArray
  @ParameterInfo(key: "view_separator") private var viewSeparator: MLXArray
  private let unlimitedCrops: UnlimitedOCRBase.CropLayout?

  public var vocabularySize: Int { config.text.vocabulary }
  public var kvHeads: [Int] { Array(repeating: config.text.heads, count: config.text.layers) }
  public var kvCacheStart: KVCacheStart { .compressed(headDim: config.text.headDim) }
  public var loraLayers: [Module] { languageModel.model.loraLayers }
  public var inputOnlyEmbeddings: [Embedding] { [languageModel.model.embedding] }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    guard let window = config.referenceWindow else {
      return try kvHeads.map { _ in
        try makeAttentionKVCache(parameters: parameters, start: kvCacheStart)
      }
    }
    return try kvHeads.map { _ in
      try RotatingKVCache.referenceSliding(generatedWindow: window, parameters: parameters)
    }
  }

  public convenience init(_ config: DeepseekOCRConfiguration) {
    self.init(config, unlimitedCrops: nil)
  }

  init(_ config: DeepseekOCRConfiguration, unlimitedCrops: UnlimitedOCRBase.CropLayout?) {
    self.config = config
    self.unlimitedCrops = unlimitedCrops
    _languageModel.wrappedValue = DeepseekOCRDecoder(config.text)
    _samModel.wrappedValue = DeepseekOCRSAM(config)
    _visionModel.wrappedValue = DeepseekOCRCLIP(config.clip)
    projector = OCRProjector(config)
    _imageNewline.wrappedValue = MLXArray.zeros([config.text.width])
    _viewSeparator.wrappedValue = MLXArray.zeros([config.text.width])
  }

  public func validate(tokenizer: any Tokenizer) throws {
    guard try deepseekOCRMarker(using: tokenizer, model: "DeepSeek-OCR") == config.imageTokenId,
      let bos = tokenizer.bosToken, tokenizer.convertTokenToId(bos) == 0, tokenizer.eosTokenId == 1
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the DeepSeek-OCR image, BOS and EOS token IDs.")
    }
  }

  private func projectedGrid(_ pixels: MLXArray) throws -> MLXArray {
    let side = pixels.dim(1) / OCRShape.stride
    let width = config.text.width
    let sam = try samModel(pixels).reshaped(1, side * side, config.clip.width)
    let clip = try visionModel(sam)
    return projector.layers(concatenated([clip, sam], axis: -1)).reshaped(side, side, width)
  }

  private func featureRows(_ grid: MLXArray) -> MLXArray {
    let width = config.text.width
    let newline = broadcast(imageNewline, to: [grid.dim(0), 1, width])
    return concatenated([grid, newline], axis: 1).reshaped(-1, width)
  }

  /// Each crop uses at most the global encoder's workspace. Finish one before encoding the next.
  func pageFeatures(_ pixels: MLXArray, localTiles: LMInput.ProcessedImage.LocalTiles? = nil) throws
    -> MLXArray
  {
    let width = config.text.width
    var views: [MLXArray] = []
    if let localTiles {
      let geometry = try Self.tileGeometry(
        localTiles, maximumTiles: unlimitedCrops?.maximumTiles ?? OCRShape.defaultTiles)
      guard geometry.side <= pixels.dim(1) / OCRShape.stride else {
        throw VLMError.processing("DeepSeek-OCR crops must fit the global encoder.")
      }
      var grids: [MLXArray] = []
      for index in 0..<(localTiles.rows * localTiles.columns) {
        try Task.checkCancellation()
        let grid = try projectedGrid(localTiles.pixels[index..<(index + 1), 0..., 0..., 0...])
        try checkedEval(grid)
        grids.append(grid)
      }
      let side = geometry.side
      let joined = stacked(grids, axis: 0)
        .reshaped(localTiles.rows, localTiles.columns, side, side, width)
        .transposed(axes: OCRShape.tileRows)
        .reshaped(localTiles.rows * side, localTiles.columns * side, width)
      views.append(featureRows(joined))
    }
    views.append(featureRows(try projectedGrid(pixels)))
    views.append(viewSeparator.reshaped(1, width))
    return concatenated(views, axis: 0)
  }

  static func tileGeometry(
    _ tiles: LMInput.ProcessedImage.LocalTiles, maximumTiles: Int = OCRShape.defaultTiles
  ) throws
    -> (side: Int, slots: Int)
  {
    let pixels = tiles.pixels
    guard (OCRShape.firstCropCount...OCRShape.maximumTiles).contains(maximumTiles),
      (1...maximumTiles).contains(tiles.rows), (1...maximumTiles).contains(tiles.columns),
      (OCRShape.firstCropCount...maximumTiles).contains(tiles.rows * tiles.columns),
      pixels.ndim == OCRShape.imageRank,
      pixels.dim(0) == tiles.rows * tiles.columns,
      (OCRShape.stride...OCRShape.tileSize).contains(pixels.dim(1)),
      pixels.dim(1).isMultiple(of: OCRShape.stride),
      pixels.dim(1) == pixels.dim(OCRShape.widthAxis),
      pixels.dim(OCRShape.channelAxis) == OCRShape.channels,
      [.float16, .bfloat16, .float32].contains(pixels.dtype)
    else { throw VLMError.processing("Check the DeepSeek-OCR local crop dimensions.") }
    let side = pixels.dim(1) / OCRShape.stride
    return (side, tiles.rows * side * (tiles.columns * side + 1))
  }

  func inputEmbeddings(_ input: LMInput) throws -> MLXArray {
    let ids = input.text.tokens
    guard let image = input.image, input.video == nil, input.audio == nil, input.text.masksNothing,
      ids.ndim == OCRShape.tokenRank, ids.dim(0) == 1, ids.dtype.isInteger,
      ids.size <= config.maxPositionEmbeddings,
      image.pixels.shape == [1, config.imageSize, config.imageSize, OCRShape.channels],
      [.float16, .bfloat16, .float32].contains(image.pixels.dtype),
      let frames = image.frames, frames.count == 1, frames[0].t == 1,
      frames[0].h == config.side, frames[0].w == config.side
    else { throw VLMError.processing("Check the DeepSeek-OCR page dimensions and context length.") }
    let cropSlots: Int
    if let tiles = image.localTiles {
      let geometry = try Self.tileGeometry(
        tiles, maximumTiles: unlimitedCrops?.maximumTiles ?? OCRShape.defaultTiles)
      if config.referenceWindow != nil {
        guard let unlimitedCrops, geometry.side * OCRShape.stride == unlimitedCrops.tileSize else {
          throw VLMError.processing("Use validated Unlimited-OCR local crop settings.")
        }
      }
      cropSlots = geometry.slots
    } else {
      cropSlots = 0
    }
    let slots = config.slots + cropSlots
    guard ids.size > slots + 1 else {
      throw VLMError.processing("Check the DeepSeek-OCR page dimensions and context length.")
    }
    let tokens = ids.asArray(Int.self)
    guard tokens[0] == 0, tokens.allSatisfy({ (0..<vocabularySize).contains($0) }),
      tokens[1...slots].allSatisfy({ $0 == config.imageTokenId }),
      !tokens.dropFirst(1 + slots).contains(config.imageTokenId)
    else {
      throw VLMError.processing("The image positions do not match the DeepSeek-OCR feature grid.")
    }
    let text = languageModel.model.embedding(ids)
    let imageRows = try pageFeatures(image.pixels, localTiles: image.localTiles)
      .asType(text.dtype).expandedDimensions(axis: 0)
    return concatenated(
      [text[0..., ..<1, 0...], imageRows, text[0..., (1 + slots)..., 0...]], axis: 1)
  }

  public func prepare(
    _ input: LMInput,
    cache: [any KVCache],
    state _: LMOutput.State?,
    prefill: PrefillParameters
  ) throws -> PrepareResult {
    try Task.checkCancellation()
    guard cache.isEmpty || (cache.count == kvHeads.count && cache.allSatisfy({ $0.offset == 0 }))
    else {
      throw VLMError.processing("Start the DeepSeek-OCR page with an empty cache.")
    }
    if let window = config.referenceWindow {
      guard !cache.isEmpty,
        cache.allSatisfy({ ($0 as? RotatingKVCache)?.referenceSlidingWindow == window })
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Use the native Unlimited-OCR reference cache.")
      }
    }
    let x = try inputEmbeddings(input)
    try RotatingKVCache.bindReferencePrompt(in: cache, tokens: x.dim(1))
    return try languageModel.prefill(x, cache: cache, parameters: prefill)
  }

  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    languageModel(inputs, cache: cache)
  }

  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    var prepared = try checkpoint.mapNames(Self.checkpointName)
    let expected = Dictionary(
      uniqueKeysWithValues: parameters().flattened().map { ($0.0, $0.1.shape) })
    try DeepseekOCRDecoder.stackExperts(
      in: &prepared, expected: expected, config: config.text, model: "DeepSeek-OCR")
    var accepted = Set(expected.keys)
    for (name, shape) in expected {
      guard var value = prepared.weights[name] else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing or invalid DeepSeek-OCR tensor \(name).")
      }
      if value.dtype == .uint32, name.hasSuffix(".weight") {
        try validatePackedWeight(name, value: value, shape: shape, checkpoint: prepared)
        let layer = String(name.dropLast(".weight".count))
        accepted.formUnion([layer + ".scales", layer + ".biases"])
        continue
      }
      guard [.float16, .bfloat16, .float32].contains(value.dtype) else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the type of DeepSeek-OCR tensor \(name).")
      }
      if shape.count == OCRShape.imageRank, value.ndim == OCRShape.imageRank,
        name.hasSuffix(".weight"),
        value.shape != shape || checkpoint.weights["model." + name] != nil
      {
        value = value.transposed(axes: OCRShape.channelsLast)
        prepared.weights[name] = value
      }
      guard value.shape == shape else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the dimensions of DeepSeek-OCR tensor \(name).")
      }
    }
    if let extra = prepared.weights.keys.first(where: { !accepted.contains($0) }) {
      throw ModelFactoryError.invalidConfiguration("Unexpected DeepSeek-OCR tensor \(extra).")
    }
    return prepared
  }

  private static func checkpointName(_ name: String) -> String? {
    if name.hasSuffix(".rotary_emb.inv_freq")
      || name == "model.vision_model.embeddings.position_ids"
    {
      return nil
    }
    if name == "model.view_seperator" || name == "model.view_separator" {
      return "view_separator"
    }
    if name == "model.image_newline" { return "image_newline" }
    if ["model.vision_model.", "model.sam_model.", "model.projector."].contains(
      where: name.hasPrefix)
    {
      return String(name.dropFirst("model.".count))
    }
    if ["model.layers.", "model.embed_tokens.", "model.norm.", "lm_head."].contains(
      where: name.hasPrefix)
    {
      return "language_model." + name
    }
    return name
  }

  private func validatePackedWeight(
    _ name: String, value: MLXArray, shape: [Int], checkpoint: ModelCheckpoint
  ) throws {
    let layer = String(name.dropLast(".weight".count))
    guard layer.hasPrefix("language_model.") || layer == "projector.layers",
      (OCRShape.matrixRank...OCRShape.expertRank).contains(shape.count), let inputs = shape.last,
      inputs.isMultiple(of: OCRShape.quantizationGroup),
      let settings = checkpoint.perLayerQuantization?.quantization(layer: layer),
      settings.mode == .affine, settings.bits == OCRShape.affineBits,
      settings.groupSize == OCRShape.quantizationGroup,
      value.shape == Array(shape.dropLast()) + [inputs / OCRShape.valuesPerWord],
      let scales = checkpoint.weights[layer + ".scales"],
      let biases = checkpoint.weights[layer + ".biases"],
      [.float16, .bfloat16, .float32].contains(scales.dtype),
      scales.shape == Array(shape.dropLast()) + [inputs / OCRShape.quantizationGroup],
      biases.dtype == scales.dtype, biases.shape == scales.shape
    else {
      throw ModelFactoryError.invalidConfiguration("Check 4-bit DeepSeek-OCR tensor \(name).")
    }
  }
}
