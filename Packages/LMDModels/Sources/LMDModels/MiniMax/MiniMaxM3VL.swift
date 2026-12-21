//
//  MiniMaxM3VL.swift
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

// MARK: - MiniMaxM3VL

public final class MiniMaxM3VL: Module, VLMProcessorConfiguring, VLMProcessorMetadataProviding,
  KVCacheDimensionProvider,
  InputOnlyEmbeddingsProviding
{
  public let configuration: MiniMaxM3VLConfiguration
  @ModuleInfo(key: "language_model") var languageModel: MiniMaxM3Model
  @ModuleInfo(key: "vision_tower") var tower: MiniMaxM3VisionTower
  @ModuleInfo(key: "multi_modal_projector") var projection: MiniMaxM3Projector
  @ModuleInfo(key: "patch_merge_mlp") var merger: MiniMaxM3Projector

  public var vocabularySize: Int { languageModel.vocabularySize }
  public var kvHeads: [Int] { languageModel.kvHeads }
  public var kvCacheStart: KVCacheStart { .deferred }
  public var loraLayers: [Module] { languageModel.loraLayers }
  public var inputOnlyEmbeddings: [Embedding] { languageModel.inputOnlyEmbeddings }

  public init(_ config: MiniMaxM3VLConfiguration) {
    configuration = config
    _languageModel.wrappedValue = MiniMaxM3Model(config.text)
    _tower.wrappedValue = MiniMaxM3VisionTower(config)
    let width = config.text.hiddenSize
    _projection.wrappedValue = MiniMaxM3Projector(
      config.vision.hiddenSize, config.projectorHiddenSize, width)
    _merger.wrappedValue = MiniMaxM3Projector(
      width * config.mergeSize * config.mergeSize, width, width)
  }

  public static func processorConfiguration(in directory: URL, context: VLMProcessorLoadingContext)
    throws -> VLMProcessorConfiguration
  {
    let data = try MiniMaxM3VLProcessorConfiguration.resolve(directory: directory)
    try validate(configuration: context.configurationData, processor: data)
    return VLMProcessorConfiguration(data: data, processorType: "MiniMaxM3VLProcessor")
  }

  public func configuredProcessor(
    _ processor: any UserInputProcessor,
    in _: URL,
    tokenizerDirectory _: URL
  ) throws -> any UserInputProcessor {
    guard let media = processor as? MiniMaxM3VLProcessor else {
      throw ModelFactoryError.invalidConfiguration("Use MiniMaxM3VLProcessor for MiniMax M3.")
    }
    try media.config.validate(model: configuration)
    return media
  }

  public static func validate(configuration: Data, processor: Data) throws {
    let model = try JSONDecoder.json5().decode(
      MiniMaxM3VLConfiguration.self, from: configuration)
    let settings = try JSONDecoder.json5().decode(
      MiniMaxM3VLProcessorConfiguration.self, from: processor)
    try settings.validate(model: model)
  }

  public func validate(tokenizer: any Tokenizer) throws {
    let ids = try MiniMaxM3Markers(tokenizer)
    guard ids.image == configuration.imageTokenIndex,
      ids.video == configuration.videoTokenIndex,
      ids.start < vocabularySize, ids.end < vocabularySize
    else {
      throw ModelFactoryError.invalidConfiguration(
        "The tokenizer and MiniMax M3 media IDs must agree.")
    }
  }

  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    // The text loader validates packed projections and remaps per-layer affine settings.
    var prepared = try languageModel.prepareCheckpoint(checkpoint).mapNames { name in
      "language_model." + name
    }
    var media = checkpoint.weights.filter { name, _ in
      languageModel.excludedCheckpointNamespaces.contains { name.hasPrefix($0 + ".") }
    }
    for (name, expected) in parameters().flattened() where !name.hasPrefix("language_model.") {
      guard let weight = media.removeValue(forKey: name), weight.shape == expected.shape,
        [.float16, .bfloat16, .float32].contains(weight.dtype)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing or incompatible MiniMax M3 vision tensor \(name).")
      }
      prepared.weights[name] = weight
    }
    if let name = media.keys.min() {
      throw ModelFactoryError.invalidConfiguration("Unexpected MiniMax M3 tensor \(name).")
    }
    return prepared
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try languageModel.newCache(parameters: parameters)
  }

  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    languageModel(inputs, cache: cache)
  }

  /// Each image or video segment has its own attention matrix and temporal origin.
  func visualFeatures(_ pixels: MLXArray, grids: [THW]) throws -> MLXArray {
    let merge = configuration.mergeSize
    let maximum = configuration.vision.maxFrames
    let matrixRank = 2
    guard pixels.ndim == matrixRank, pixels.dim(1) == configuration.patchWidth, !grids.isEmpty
    else {
      throw VLMError.processing("Check MiniMax M3 pixel and grid dimensions.")
    }
    var offset = 0
    var results = [MLXArray]()
    for grid in grids {
      let count = try configuration.patchCount(grid)
      guard count <= pixels.dim(0) - offset else {
        throw VLMError.processing("The MiniMax M3 grid exceeds the supplied patch count.")
      }
      for start in stride(from: 0, to: grid.t, by: maximum) {
        try Task.checkCancellation()
        let segment = THW(min(maximum, grid.t - start), grid.h, grid.w)
        let end = offset + segment.product
        let positions = MiniMaxM3Rotary(configuration, grid: segment)
        let features = tower.model(pixels[offset..<end, 0...], positions: positions)
        // Project each patch before grouping adjacent patches in merge order.
        let projected = projection(features)
        let merged = merger(
          projected.reshaped(-1, merge * merge * configuration.text.hiddenSize))
        if end < pixels.dim(0) { eval(merged) }
        results.append(merged)
        offset = end
      }
    }
    guard offset == pixels.dim(0) else {
      throw VLMError.processing("The MiniMax M3 grid omits supplied patches.")
    }
    return results.count == 1 ? results[0] : concatenated(results)
  }

  private func positions(
    token: Int, in ids: [Int], grids: [THW], video: Bool
  ) throws -> [Int] {
    let merge = configuration.mergeSize
    var runs = [Int]()
    var positions = [Int]()
    for (index, id) in ids.enumerated() where id == token {
      if index == 0 || ids[index - 1] != id { runs.append(0) }
      runs[runs.count - 1] += 1
      positions.append(index)
    }
    var index = 0
    for grid in grids {
      let count = try configuration.patchCount(grid)
      guard video || grid.t == 1, grid.t <= runs.count - index else {
        throw VLMError.processing("Check the number of MiniMax M3 image and video markers.")
      }
      let length = count / grid.t / (merge * merge)
      for _ in 0..<grid.t {
        guard runs[index] == length else {
          throw VLMError.processing(
            "MiniMax M3 media markers differ from the patch grid.")
        }
        index += 1
      }
    }
    guard index == runs.count else {
      throw VLMError.processing("Unexpected MiniMax M3 media markers.")
    }
    return positions
  }

  public func prepare(
    _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    let matrixRank = 2
    let tokens = input.text.tokens
    guard input.audio == nil, input.text.masksNothing, (1...matrixRank).contains(tokens.ndim),
      tokens.dim(-1) == tokens.size
    else {
      throw VLMError.processing("Use one unpadded MiniMax M3 text, image or video prompt.")
    }
    try languageModel.validateCache(cache, tokenCount: tokens.size)
    let ids = tokens.asArray(Int.self)
    let images = input.image?.frames ?? []
    let videos = input.video?.frames ?? []
    let imageRows = try positions(
      token: configuration.imageTokenIndex, in: ids, grids: images, video: false)
    let videoRows = try positions(
      token: configuration.videoTokenIndex, in: ids, grids: videos, video: true)
    if input.image == nil, input.video == nil {
      return try languageModel.prepare(
        LMInput(tokens: tokens.reshaped(-1)), cache: cache, state: state, prefill: prefill)
    }
    let embeddings = languageModel.embedTokens(tokens.reshaped(1, -1))
    if let image = input.image {
      let features = try visualFeatures(image.pixels, grids: images)
      embeddings[0, MLXArray(imageRows), 0...] = features.asType(embeddings.dtype)
    }
    if let video = input.video {
      let features = try visualFeatures(video.pixels, grids: videos)
      embeddings[0, MLXArray(videoRows), 0...] = features.asType(embeddings.dtype)
    }
    // MiniMax uses ordinary text positions for the merged visual tokens.
    let processed = try prefill.forEachChunk(total: tokens.size) { range in
      _ = languageModel.forward(embeddings: embeddings[0..., range, 0...], cache: cache)
      // Complete the writes before the next chunk allocates its cache pages.
      try checkedEval(cache)
    }
    let logits = languageModel.forward(
      embeddings: embeddings[0..., processed..., 0...], cache: cache)
    prefill.progress?(tokens.size, tokens.size)
    return .logits(LMOutput(logits: logits, state: state))
  }
}
