//
//  GLM5NextVision.swift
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

public final class GLM5NextVision: Module, VLMProcessorConfiguring, PreparedInputSplitting {
  public let configuration: GLM5NextVisionConfiguration
  @ModuleInfo(key: "language_model") var language: GLM5NextModel
  @ModuleInfo(key: "vision_tower") var tower: any GlmVisionEncoder

  public var maxPositionEmbeddings: Int { language.maxPositionEmbeddings }
  public var vocabularySize: Int { language.vocabularySize }
  public var toolCallFormat: ToolCallFormat? { language.toolCallFormat }
  public var reasoningConfig: ReasoningConfig? { language.reasoningConfig }
  public var loraLayers: [Module] { language.loraLayers }
  public var excludedCheckpointNamespaces: [String] {
    language.excludedCheckpointNamespaces.filter { namespace in
      !namespace.contains("visual") && !namespace.contains("vision")
    }
  }

  public init(_ config: GLM5NextVisionConfiguration) {
    configuration = config
    _language.wrappedValue = GLM5NextModel(config.language)
    _tower.wrappedValue = makeGlmVisionEncoder(
      config.vision, projectionWidth: config.projectionIntermediateSize, limit: config.limit)
    super.init()
  }

  public func configuredProcessor(
    _ processor: any UserInputProcessor,
    in directory: URL,
    tokenizerDirectory _: URL
  ) throws -> any UserInputProcessor {
    guard var input = processor as? GLM5NextProcessor else {
      throw ModelFactoryError.invalidConfiguration(
        "Select Glm5NextProcessor for GLM-5 Next vision.")
    }
    try input.configure(
      configuration, videoURL: directory.appendingPathComponent("video_preprocessor_config.json"))
    return input
  }

  public static func validate(configuration: Data, processor: Data) throws {
    let config = try JSONDecoder.json5().decode(
      GLM5NextVisionConfiguration.self, from: configuration)
    let image = try JSONDecoder.json5().decode(GLM5NextImageConfiguration.self, from: processor)
    try image.validate(config.vision)
  }

  public static func validateVideo(configuration: Data, processor: Data, video: Data) throws {
    try validate(configuration: configuration, processor: processor)
    let image = try JSONDecoder.json5().decode(GLM5NextImageConfiguration.self, from: processor)
    let settings = try JSONDecoder.json5().decode(GLM5NextVideoConfiguration.self, from: video)
    try settings.validate(image)
  }

  public func validate(tokenizer: any Tokenizer) throws {
    try configuration.validate(tokenizer: tokenizer)
  }

  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    let visual = ["model.visual.", "vision_tower.", "vision_model.", "visual."]
    func visionName(_ key: String) -> String? {
      guard let prefix = visual.first(where: { key.hasPrefix($0) }) else { return nil }
      return "model.visual." + key.dropFirst(prefix.count)
    }
    let text = try checkpoint.mapNames { key in
      if visionName(key) != nil { return nil }
      return key.hasPrefix("language_model.")
        ? String(key.dropFirst("language_model.".count)) : key
    }
    var result = try language.prepareCheckpoint(text).mapNames { "language_model." + $0 }
    let images = try checkpoint.mapNames(visionName)
    let shapes = configuration.tensorShapes
    guard images.weights.count == shapes.count else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the complete GLM-5 Next vision tensor set.")
    }
    for (key, shape) in shapes {
      guard var value = images.weights[key],
        [.float32, .bfloat16, .float16].contains(value.dtype)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing or invalid visual projection \(key).")
      }
      if key == "model.visual.patch_embed.proj.weight"
        || key == "model.visual.downsample.weight"
      {
        if value.shape == shape {
          value = value.movedAxis(source: 1, destination: -1)
        } else {
          let channelAxes = 2
          let native = [shape[0]] + Array(shape.dropFirst(channelAxes)) + [shape[1]]
          guard value.shape == native else {
            throw ModelFactoryError.invalidConfiguration(
              "Check the convolution dimensions for \(key).")
          }
        }
      } else if value.shape != shape {
        throw ModelFactoryError.invalidConfiguration(
          "Check the GLM-5 Next projection \(key).")
      }
      result.weights["vision_tower." + key.dropFirst("model.visual.".count)] = value
    }
    return result
  }

  private func validate(
    _ pixels: MLXArray, frames: [THW]?, video: Bool, budget: Int
  ) throws -> [THW] {
    let vision = configuration.vision
    guard let frames, !frames.isEmpty, pixels.dtype.isFloatingPoint else {
      throw VLMError.processing("Each GLM-5 Next visual input needs pixels and a grid.")
    }
    var rows = 0
    let limit = budget * vision.spatialMergeSize * vision.spatialMergeSize
    for grid in frames {
      guard grid.t > 0, video || grid.t == 1, grid.h > 0, grid.w > 0,
        grid.h.isMultiple(of: vision.spatialMergeSize),
        grid.w.isMultiple(of: vision.spatialMergeSize),
        grid.t <= (limit - rows) / grid.h / grid.w
      else {
        throw VLMError.processing("Check the GLM-5 Next media grid against the prompt.")
      }
      rows += grid.product
    }
    let width = vision.inChannels * vision.temporalPatchSize * vision.patchSize * vision.patchSize
    guard pixels.shape == [rows, width] else {
      throw VLMError.processing("The GLM-5 Next pixel rows do not match the grid.")
    }
    return frames
  }

  private func slots(_ ids: [Int], input: LMInput) throws -> (
    images: [Int], videos: [Int]
  ) {
    let images =
      try input.image.map { still in
        try validate(still.pixels, frames: still.frames, video: false, budget: ids.count)
      } ?? []
    let videos =
      try input.video.map { clip in
        try validate(clip.pixels, frames: clip.frames, video: true, budget: ids.count)
      } ?? []
    let config = configuration
    let invalid = VLMError.processing(
      "Match every GLM-5 Next media marker to one complete grid.")
    var still: [Int] = []
    var movie: [Int] = []
    var cursor = 0
    var image = 0
    var video = 0
    var frame: Int?
    func nextGrid() throws -> THW {
      if let current = frame {
        guard current < videos[video].t else { throw invalid }
        frame = current + 1
        return videos[video]
      }
      guard image < images.count else { throw invalid }
      defer { image += 1 }
      return images[image]
    }
    while cursor < ids.count {
      let id = ids[cursor]
      cursor += 1
      if id == config.videoStartTokenId {
        guard frame == nil, video < videos.count else { throw invalid }
        frame = 0
      } else if id == config.videoEndTokenId {
        guard let current = frame, current == videos[video].t else { throw invalid }
        frame = nil
        video += 1
      } else if id == config.imageStartTokenId {
        let grid = try nextGrid()
        let end = cursor + grid.h * grid.w / GLM5ImageGrid.mergedArea
        guard end < ids.count, ids[end] == config.imageEndTokenId,
          ids[cursor..<end].allSatisfy({ $0 == config.imageTokenId })
        else { throw invalid }
        if frame == nil {
          still.append(contentsOf: cursor..<end)
        } else {
          movie.append(contentsOf: cursor..<end)
        }
        cursor = end + 1
      } else if id == config.imageTokenId || id == config.videoTokenId
        || id == config.imageEndTokenId
      {
        throw invalid
      }
    }
    guard image == images.count, video == videos.count, frame == nil else { throw invalid }
    return (still, movie)
  }

  public func prepare(
    _ input: LMInput, cache: [KVCache], state _: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    guard input.audio == nil, input.text.masksNothing else {
      throw VLMError.processing("Use an unpadded GLM-5 Next vision prompt without audio.")
    }
    return try language.prepareVisualText(
      input.text,
      cache: cache,
      prefill: prefill
    ) { embeddings, ids in
      let slots = try slots(ids, input: input)
      func features(_ pixels: MLXArray, _ grids: [THW]) -> MLXArray {
        tower(pixels.asType(tower.patchDType), frames: grids)
      }
      if let still = input.image, let images = still.frames {
        let rows = features(still.pixels, images).asType(embeddings.dtype)
        embeddings[0, MLXArray(slots.images), 0...] = rows
      }
      if let movie = input.video, let videos = movie.frames {
        let rows = features(movie.pixels, videos).asType(embeddings.dtype)
        embeddings[0, MLXArray(slots.videos), 0...] = rows
      }
    }
  }

  private func validSlots(_ input: LMInput) -> Bool {
    do {
      _ = try slots(input.text.tokens.asArray(Int.self), input: input)
      return true
    } catch {
      return false
    }
  }

  public func splitPreparedInput(_ input: LMInput, droppingFirst count: Int) -> LMInput? {
    guard input.video == nil,
      validSlots(input),
      let suffix = QwenVL.splitPreparedInput(
        input,
        droppingFirst: count,
        imageTokenId: configuration.imageTokenId,
        videoTokenId: configuration.videoTokenId,
        mergeSize: configuration.vision.spatialMergeSize),
      validSlots(suffix)
    else { return nil }
    return suffix
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try language.newCache(parameters: parameters)
  }

  public func callAsFunction(
    _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
  ) -> LMOutput {
    language(input, cache: cache, state: state)
  }

  public func nextTokenLogits(
    _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
  ) -> LMOutput {
    language.nextTokenLogits(input, cache: cache, state: state)
  }
}
