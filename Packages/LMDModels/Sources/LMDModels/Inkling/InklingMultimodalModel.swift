//
//  InklingMultimodalModel.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let maximumByte: Float = 255
private let defaultMaxEdge = 2_048
private let rgbChannels = 3
private let roundingOffset = 0.5
private let matrixRank = 2

struct InklingImagePreprocessing: Decodable {
  let mean: [Float]
  let std: [Float]
  let multiplier: Float
  let resizeFraction: Double?
  let maximumUpscaledEdge: Int?

  enum CodingKeys: String, CodingKey {
    case mean = "image_mean"
    case std = "image_std"
    case multiplier = "rescale_factor"
    case resizeFraction = "rescale_image_frac"
    case maximumUpscaledEdge = "rescale_image_max_upscaled_long_edge"
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    let meanRed: Float = 0.48145466
    let meanGreen: Float = 0.4578275
    let meanBlue: Float = 0.40821073
    let standardMean = [meanRed, meanGreen, meanBlue]
    let redDeviation: Float = 0.26862954
    let greenDeviation: Float = 0.26130258
    let blueDeviation: Float = 0.27577711
    let standardDeviation = [redDeviation, greenDeviation, blueDeviation]
    mean = try values.decodeIfPresent([Float].self, forKey: .mean) ?? standardMean
    std = try values.decodeIfPresent([Float].self, forKey: .std) ?? standardDeviation
    multiplier = try values.decodeIfPresent(Float.self, forKey: .multiplier) ?? (1 / maximumByte)
    resizeFraction = try values.decodeIfPresent(Double.self, forKey: .resizeFraction)
    maximumUpscaledEdge =
      values.contains(.maximumUpscaledEdge)
      ? try values.decodeIfPresent(Int.self, forKey: .maximumUpscaledEdge) : defaultMaxEdge
    guard mean.count == rgbChannels, mean.allSatisfy(\.isFinite), std.count == rgbChannels,
      std.allSatisfy({ $0.isFinite && $0 > 0 }), multiplier.isFinite, multiplier > 0,
      (resizeFraction ?? 1).isFinite, (resizeFraction ?? 1) > 0,
      (maximumUpscaledEdge ?? 1) > 0
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Inkling RGB normalization and resize settings.")
    }
  }
}

// MARK: - InklingPreparedImagePrompt

struct InklingPreparedImagePrompt {
  let tokens: MLXArray
  let patches: MLXArray?
}

// MARK: - InklingImagePromptProcessor

struct InklingImagePromptProcessor {
  private let settings: InklingImagePreprocessing
  private let patchSize: Int
  private let temporalSize: Int
  private let valuesPerPatch: Int
  private let imageToken: Int
  private let maximumPositions: Int

  init(
    _ settings: InklingImagePreprocessing,
    vision: InklingVisionConfiguration,
    imageToken: Int,
    maximumPositions: Int
  ) throws {
    guard vision.channels == rgbChannels, vision.patchSize > 0, vision.temporalPatchSize > 0,
      imageToken >= 0, imageToken <= Int32.max, maximumPositions > 0,
      maximumPositions <= Int32.max
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Inkling image patch and token dimensions.")
    }
    self.settings = settings
    patchSize = vision.patchSize
    temporalSize = vision.temporalPatchSize
    valuesPerPatch = try Self.product([patchSize, patchSize, temporalSize, rgbChannels])
    self.imageToken = imageToken
    self.maximumPositions = maximumPositions
  }

  func prepare(tokens: [Int], images: [UserInput.Image]) throws -> InklingPreparedImagePrompt {
    try validate(tokens: tokens, images: images.count)
    return try prepareRGB(tokens: tokens, images: images.map { try RGB8Image($0) })
  }

  func prepareRGB(tokens: [Int], images originals: [RGB8Image]) throws -> InklingPreparedImagePrompt
  {
    try validate(tokens: tokens, images: originals.count)
    let images = try originals.map(resize)
    let counts = try images.map { image in
      try Self.product([tileRows(image.height), tileColumns(image.width)])
    }
    var total = tokens.count - images.count
    for count in counts {
      guard count <= maximumPositions - total else {
        throw VLMError.processing(
          "Expanded Inkling image tokens exceed the context window.")
      }
      total += count
    }
    var expanded: [Int] = []
    expanded.reserveCapacity(total)
    var countsIterator = counts.makeIterator()
    for token in tokens {
      if token == imageToken, let count = countsIterator.next() {
        expanded.append(contentsOf: repeatElement(imageToken, count: count))
      } else {
        expanded.append(token)
      }
    }
    var patches: MLXArray?
    if !images.isEmpty {
      let patchCount = counts.reduce(0, +)
      var samples: [Float] = []
      samples.reserveCapacity(try Self.product([valuesPerPatch, patchCount]))
      for image in images { appendPatches(of: image, to: &samples) }
      patches = MLXArray(samples, [patchCount, temporalSize, patchSize, patchSize, rgbChannels])
    }
    return InklingPreparedImagePrompt(
      tokens: MLXArray(expanded, [1, expanded.count]), patches: patches)
  }

  private func validate(tokens: [Int], images: Int) throws {
    guard !tokens.isEmpty, tokens.count <= maximumPositions,
      tokens.allSatisfy((0...Int(Int32.max)).contains)
    else {
      throw VLMError.processing("Check the Inkling prompt length.")
    }
    guard tokens.count(where: { $0 == imageToken }) == images else {
      throw VLMError.processing("Provide one Inkling image placeholder per image.")
    }
  }

  private func resize(_ image: RGB8Image) throws -> RGB8Image {
    guard image.width > 0, image.height > 0 else {
      throw VLMError.imageProcessingFailure("Inkling requires a nonempty image.")
    }
    guard let fraction = settings.resizeFraction else { return image }
    let edge = max(image.width, image.height)
    var destination = Double(edge) * fraction
    if let maximum = settings.maximumUpscaledEdge {
      destination = min(destination, Double(max(maximum, edge)))
    }
    let ratio = destination / Double(edge)
    if ratio == 1 { return image }
    guard let width = Int(exactly: floor(Double(image.width) * ratio + roundingOffset)),
      let height = Int(exactly: floor(Double(image.height) * ratio + roundingOffset)),
      width > 0, height > 0
    else {
      throw VLMError.imageProcessingFailure(
        "Inkling image resizing produced invalid dimensions.")
    }
    let tiles = try Self.product([tileRows(height), tileColumns(width)])
    guard tiles <= maximumPositions else {
      throw VLMError.processing("The resized Inkling image exceeds the context window.")
    }
    _ = try Self.product([width, height, rgbChannels])
    return image.resizedPILLanczos(width: width, height: height)
  }

  private func tileRows(_ height: Int) -> Int {
    (height - 1) / patchSize + 1
  }

  private func tileColumns(_ width: Int) -> Int {
    // Inkling keeps a final padded column when width is an exact patch multiple.
    width / patchSize + 1
  }

  private func appendPatches(of image: RGB8Image, to samples: inout [Float]) {
    func normalize(_ sample: Float, channel: Int) -> Float {
      (sample * settings.multiplier - settings.mean[channel]) / settings.std[channel]
    }
    let padded = (0..<rgbChannels).map { normalize(-1, channel: $0) }
    for tileY in 0..<tileRows(image.height) {
      for tileX in 0..<tileColumns(image.width) {
        let start = samples.count
        for row in 0..<patchSize {
          let y = tileY * patchSize + row
          for column in 0..<patchSize {
            let x = tileX * patchSize + column
            if x >= image.width || y >= image.height {
              samples.append(contentsOf: padded)
            } else {
              let index = (y * image.width + x) * rgbChannels
              for channel in 0..<rgbChannels {
                samples.append(
                  normalize(Float(image.bytes[index + channel]), channel: channel)
                )
              }
            }
          }
        }
        let end = samples.count
        if temporalSize > 1 {
          let still = Array(samples[start..<end])
          for _ in 1..<temporalSize { samples.append(contentsOf: still) }
        }
      }
    }
  }

  private static func product(_ factors: [Int]) throws -> Int {
    var result = 1
    for factor in factors {
      guard factor > 0, factor <= Int(Int32.max) / result else {
        throw VLMError.imageProcessingFailure(
          "Inkling image patches exceed the tensor limit.")
      }
      result *= factor
    }
    return result
  }
}

// MARK: - InklingMultimodalModel

/// Assembles first-generation Inkling media embeddings with its text decoder.
final class InklingMultimodalModel: Module {
  @ModuleInfo(key: "language_model") private var text: InklingTextModel
  @ModuleInfo(key: "vision_tower") private var vision: InklingVisionModel
  @ModuleInfo(key: "audio_tower") private var audio: InklingAudioModel
  private let checkpoint: InklingCheckpointConfiguration

  init(_ checkpoint: InklingCheckpointConfiguration) throws {
    self.checkpoint = checkpoint
    _text.wrappedValue = try InklingTextModel(checkpoint.text)
    _vision.wrappedValue = try InklingVisionModel(
      checkpoint.vision, textWidth: checkpoint.text.hiddenSize)
    _audio.wrappedValue = try InklingAudioModel(
      checkpoint.audio, textWidth: checkpoint.text.hiddenSize)
    super.init()
  }
}

// MARK: - InklingMultimodalModel

extension InklingMultimodalModel: VLMProcessorMetadataProviding {
  var loraLayers: [Module] { text.loraLayers }

  static func processorConfiguration(
    in directory: URL,
    context: VLMProcessorLoadingContext
  ) throws -> VLMProcessorConfiguration {
    let url = directory.appendingPathComponent("processor_config.json")
    let decoder = JSONDecoder.json5()
    let bundle = [
      "model": try decoder.decode(JSONValue.self, from: context.configurationData),
      "processor": try decoder.decode(JSONValue.self, from: Data(contentsOf: url)),
    ]
    return VLMProcessorConfiguration(
      data: try JSONEncoder().encode(bundle), processorType: "InklingProcessor")
  }

  func prepareCheckpoint(_ weights: ModelCheckpoint) throws -> ModelCheckpoint {
    try InklingCheckpointWeights.prepare(
      weights, text: text, configuration: checkpoint.text, modelOpt: checkpoint.modelOpt)
  }

  func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    guard parameters?.maxKVSize == nil, parameters?.kvBits == nil,
      parameters?.attentionFormat == nil
    else {
      throw VLMError.processing(
        "Use native uncompressed caches for first-generation Inkling.")
    }
    return text.makeCache().map { CacheList($0.attention, $0.convolutions) }
  }

  private func layerCaches(_ cache: [KVCache]) throws -> [InklingDenseLayerCache] {
    try cache.map { layer in
      guard let pair = layer as? CacheList, pair.metaState.first == "2",
        let attention = pair[0] as? KVCacheSimple,
        let convolution = pair[1] as? ArraysCache, convolution.metaState.first == "4",
        pair.offset == attention.offset, convolution.offset == attention.offset
      else {
        throw VLMError.processing(
          "The Inkling attention and convolution cache offsets must match.")
      }
      return InklingDenseLayerCache(attention: attention, convolutions: convolution)
    }
  }

  private func synchronize(_ cache: [KVCache], layers: [InklingDenseLayerCache]) {
    for (pair, layer) in zip(cache, layers) {
      (pair as? CacheList)?.offset = layer.attention.offset
      layer.convolutions.offset = layer.attention.offset
    }
  }

  func prepare(
    _ input: LMInput, cache: [KVCache], state _: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    guard input.video == nil, input.text.tokens.ndim == matrixRank,
      input.text.tokens.dim(0) == 1, input.text.tokens.size > 0,
      input.text.mask.map({ $0.all().item(Bool.self) }) != false, input.audio?.mask == nil
    else {
      throw VLMError.processing("Prepare an unpadded Inkling text, image or audio prompt.")
    }
    let layers = try layerCaches(cache)
    var features: [InklingPromptFeatures] = []
    if let pixels = input.image?.pixels {
      features.append(
        try InklingPromptFeatures(token: checkpoint.imageToken, values: vision(pixels)))
    }
    if let buckets = input.audio?.features {
      features.append(
        try InklingPromptFeatures(token: checkpoint.audioToken, values: audio(buckets)))
    }
    let ids = input.text.tokens.asArray(Int.self)
    for token in [checkpoint.imageToken, checkpoint.audioToken] {
      if ids.contains(token), !features.contains(where: { $0.token == token }) {
        throw VLMError.processing("Provide features for each Inkling media placeholder.")
      }
    }
    let embeddings = try text.embeddings(input.text.tokens, media: features)
    let length = embeddings.dim(1)
    let offset = layers.first?.attention.offset ?? 0
    guard length <= checkpoint.text.maxPositions - offset else {
      throw VLMError.processing("The Inkling media prompt exceeds the context window.")
    }
    let consumed = try prefill.forEachChunk(total: length) { range in
      let logits = try text.forward(embeddings[0..., range, 0...], cache: layers)
      synchronize(cache, layers: layers)
      try MLX.checkedEval(logits, cache.flatMap { $0.innerState() })
    }
    let logits = try text.forward(embeddings[0..., consumed..., 0...], cache: layers)
    synchronize(cache, layers: layers)
    prefill.progress?(length, length)
    return .logits(LMOutput(logits: logits[0..., (-1)..., 0...]))
  }

  func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    // LanguageModel requires a nonthrowing decode after prompt and cache validation.
    let result = Result {
      let layers = try cache.map(layerCaches) ?? text.makeCache()
      let output = try text(inputs, cache: layers)
      if let cache { synchronize(cache, layers: layers) }
      return output
    }
    let logits: MLXArray?
    let failure: String
    switch result {
    case .success(let output):
      logits = output
      failure = ""
    case .failure(let error):
      logits = nil
      failure = "Invalid Inkling cache or token: \(error)"
    }
    precondition(logits != nil, failure)
    return logits.unsafelyUnwrapped
  }
}
