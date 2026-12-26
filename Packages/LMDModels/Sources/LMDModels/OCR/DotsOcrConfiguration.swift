//
//  DotsOcrConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//
//  This implementation adapts mlx-vlm's models/dots_ocr.

import Foundation
import MLXLMCommon
import MLXVLM

enum DotsLayout {
  static let channels = 3
  static let matrixRank = 2
  static let kvHeads = 2
  static let rotaryPair = 2
  static let embeddingWidth = 1_536
  static let visionIntermediate = 4_224
  static let visionLayers = 42
  static let heads = 12
  static let patch = 14
  static let merge = 2
  static let visionEpsilon: Float = 1e-5
  static let imageToken = 151_665
  static let vocabulary = 151_936
  static let layers = 28
  static let intermediate = 8_960
  static let epsilon: Float = 1e-6
  static let rotaryBase: Float = 1_000_000
  static let maxPixels = 1_003_520
  static let rotaryGroup = 4
}

// MARK: - DotsOcrConfiguration

public struct DotsOcrConfiguration: Decodable, Sendable {
  let text: Text
  let tied: Bool
  let vision: Vision
  public let imageTokenId: Int
  let vocabularySize: Int

  private enum Key: String, CodingKey {
    case modelType = "model_type"
    case text = "text_config"
    case vision = "vision_config"
    case imageToken = "image_token_id"
    case vocabulary = "vocab_size"
    case width = "hidden_size"
    case intermediate = "intermediate_size"
    case layers = "num_hidden_layers"
    case heads = "num_attention_heads"
    case kvHeads = "num_key_value_heads"
    case eps = "rms_norm_eps"
    case theta = "rope_theta"
    case traditional = "rope_traditional"
    case scaling = "rope_scaling"
    case bias = "attention_bias"
    case tied = "tie_word_embeddings"
    case embed = "embed_dim"
    case channels = "num_channels"
    case patch = "patch_size"
    case temporal = "temporal_patch_size"
    case merge = "spatial_merge_size"
    case postNorm = "post_norm"
    case useBias = "use_bias"
    case causal = "is_causal"
  }

  struct Text: Sendable {
    let width: Int
    let layers: Int
    let intermediate: Int
    let heads: Int
    let kvHeads: Int
    let eps: Float
    let theta: Float
    let traditional: Bool
    let positionScale: Float
    let bias: Bool
  }

  struct Vision: Decodable, Sendable {
    let width: Int
    let output: Int
    let intermediate: Int
    let layers: Int
    let heads: Int
    let patch: Int
    let temporal: Int
    let merge: Int
    let postNorm: Bool
    let bias: Bool
    let eps: Float

    init(from decoder: Decoder) throws {
      let values = try decoder.container(keyedBy: Key.self)
      let type = try values.decodeIfPresent(String.self, forKey: .modelType) ?? "dots_vit"
      let channels = try values.decodeIfPresent(Int.self, forKey: .channels) ?? DotsLayout.channels
      let causal = try values.decodeIfPresent(Bool.self, forKey: .causal) ?? false
      width = try values.decodeIfPresent(Int.self, forKey: .embed) ?? DotsLayout.embeddingWidth
      output = try values.decodeIfPresent(Int.self, forKey: .width) ?? DotsLayout.embeddingWidth
      intermediate =
        try values.decodeIfPresent(Int.self, forKey: .intermediate) ?? DotsLayout.visionIntermediate
      layers = try values.decodeIfPresent(Int.self, forKey: .layers) ?? DotsLayout.visionLayers
      heads = try values.decodeIfPresent(Int.self, forKey: .heads) ?? DotsLayout.heads
      patch = try values.decodeIfPresent(Int.self, forKey: .patch) ?? DotsLayout.patch
      temporal = try values.decodeIfPresent(Int.self, forKey: .temporal) ?? 1
      merge = try values.decodeIfPresent(Int.self, forKey: .merge) ?? DotsLayout.merge
      eps = try values.decodeIfPresent(Float.self, forKey: .eps) ?? DotsLayout.visionEpsilon
      postNorm = try values.decodeIfPresent(Bool.self, forKey: .postNorm) ?? true
      bias = try values.decodeIfPresent(Bool.self, forKey: .useBias) ?? false
      guard type == "dots_vit", channels == DotsLayout.channels, !causal, eps > 0,
        width > 0, intermediate > 0, layers > 0, heads > 0,
        width.isMultiple(of: heads), (width / heads).isMultiple(of: DotsLayout.rotaryGroup)
      else {
        throw ModelFactoryError.invalidConfiguration("Invalid DOTS-OCR vision configuration.")
      }
      try DotsOcrConfiguration.validatePatch(
        patch,
        merge: merge,
        temporal: temporal)
      _ = try DotsOcrConfiguration.product([width, merge, merge, width, merge, merge])
      _ = try DotsOcrConfiguration.product([width, max(intermediate, output)])
    }
  }

  static func product(_ dimensions: [Int]) throws -> Int {
    try dimensions.reduce(1) { count, dimension in
      let (result, overflow) = count.multipliedReportingOverflow(by: dimension)
      guard dimension > 0, !overflow, result <= Int(Int32.max) else {
        throw ModelFactoryError.invalidConfiguration("Invalid DOTS-OCR tensor dimensions.")
      }
      return result
    }
  }

  static func validatePatch(
    _ patch: Int,
    merge: Int,
    temporal: Int
  ) throws {
    _ = try product([DotsLayout.channels, temporal, patch, patch, merge, merge])
  }

  public init(from decoder: Decoder) throws {
    let root = try decoder.container(keyedBy: Key.self)
    guard try root.decode(String.self, forKey: .modelType) == "dots_ocr" else {
      throw ModelFactoryError.invalidConfiguration("Use dots_ocr for DOTS-OCR checkpoints.")
    }
    vision = try root.decode(Vision.self, forKey: .vision)
    imageTokenId = try root.decodeIfPresent(Int.self, forKey: .imageToken) ?? DotsLayout.imageToken
    let values: KeyedDecodingContainer<Key>
    if root.contains(.text), try !root.decodeNil(forKey: .text) {
      let nested = try root.nestedContainer(keyedBy: Key.self, forKey: .text)
      values = nested.allKeys.isEmpty ? root : nested
    } else {
      values = root
    }
    vocabularySize =
      try values.decodeIfPresent(Int.self, forKey: .vocabulary) ?? DotsLayout.vocabulary
    let width = try values.decodeIfPresent(Int.self, forKey: .width) ?? DotsLayout.embeddingWidth
    let layers = try values.decodeIfPresent(Int.self, forKey: .layers) ?? DotsLayout.layers
    let intermediate =
      try values.decodeIfPresent(Int.self, forKey: .intermediate) ?? DotsLayout.intermediate
    let heads = try values.decodeIfPresent(Int.self, forKey: .heads) ?? DotsLayout.heads
    let kvHeads =
      try values.decodeIfPresent(Int.self, forKey: .kvHeads)
      ?? (values.contains(.kvHeads) ? heads : DotsLayout.kvHeads)
    let eps = try values.decodeIfPresent(Float.self, forKey: .eps) ?? DotsLayout.epsilon
    let theta = try values.decodeIfPresent(Float.self, forKey: .theta) ?? DotsLayout.rotaryBase
    let scaling = try values.decodeIfPresent([String: StringOrNumber].self, forKey: .scaling)
    var positionScale: Float = 1
    if let scaling {
      guard scaling["type"] == .string("linear"), let factor = scaling["factor"]?.asFloat(),
        factor > 0, factor.isFinite
      else { throw ModelFactoryError.invalidConfiguration("Use linear DOTS-OCR RoPE scaling.") }
      positionScale = 1 / factor
    }
    guard width == vision.output, width > 0, intermediate > 0, layers > 0, heads > 0, kvHeads > 0,
      width.isMultiple(of: heads), (width / heads).isMultiple(of: DotsLayout.rotaryPair),
      heads.isMultiple(of: kvHeads),
      eps > 0, theta > 0, imageTokenId >= 0, imageTokenId < vocabularySize
    else {
      throw ModelFactoryError.invalidConfiguration("Invalid DOTS-OCR text or projector dimensions.")
    }
    _ = try Self.product([width, max(intermediate, vocabularySize, width)])
    tied = try values.decodeIfPresent(Bool.self, forKey: .tied) ?? false
    text = try Text(
      width: width,
      layers: layers,
      intermediate: intermediate,
      heads: heads,
      kvHeads: kvHeads,
      eps: eps,
      theta: theta,
      traditional: values.decodeIfPresent(Bool.self, forKey: .traditional) ?? false,
      positionScale: positionScale,
      bias: values.decodeIfPresent(Bool.self, forKey: .bias) ?? true)
  }

  public func validate(processor: DotsOcrProcessorConfiguration) throws {
    let image = processor.image
    guard vision.patch == image.patchSize, vision.temporal == image.temporalPatchSize,
      vision.merge == image.mergeSize
    else {
      throw ModelFactoryError.invalidConfiguration(
        "DOTS-OCR processor and vision patch sizes differ.")
    }
  }
}

// MARK: - DotsOcrProcessorConfiguration

public struct DotsOcrProcessorConfiguration: Decodable, Sendable {
  let image: Qwen3VLProcessorConfiguration
  let maxPixels: Int

  public init(from decoder: Decoder) throws {
    image = try Qwen3VLProcessorConfiguration(from: decoder)
    // Qwen2VLImageProcessor uses a fixed pixel ceiling when the checkpoint omits it.
    maxPixels = image.declaredMaxPixels ?? DotsLayout.maxPixels
    guard image.imageMean.count == DotsLayout.channels, image.imageStd.count == DotsLayout.channels,
      image.imageStd.allSatisfy({ $0 > 0 }), image.minPixels > 0, maxPixels >= image.minPixels
    else {
      throw ModelFactoryError.invalidConfiguration("Invalid DOTS-OCR image normalization or size.")
    }
    try DotsOcrConfiguration.validatePatch(
      image.patchSize,
      merge: image.mergeSize,
      temporal: image.temporalPatchSize)
  }

  func targetSize(
    height: Int,
    width: Int,
    processing: UserInput.Processing
  ) throws -> (Int, Int) {
    let minimum = processing.minPixels ?? image.minPixels
    let maximum = processing.maxPixels ?? maxPixels
    guard height > 0, width > 0, height <= Int32.max, width <= Int32.max,
      minimum > 0, maximum >= minimum, maximum <= Int32.max
    else { throw VLMError.imageProcessingFailure("Invalid DOTS-OCR image size or pixel budget.") }
    let size = try QwenVL.roundedTargetSize(
      height: height,
      width: width,
      factor: image.patchSize * image.mergeSize,
      minPixels: minimum,
      maxPixels: maximum)
    _ = try DotsOcrConfiguration.product([
      DotsLayout.channels, image.temporalPatchSize, size.0, size.1,
    ])
    return size
  }
}
