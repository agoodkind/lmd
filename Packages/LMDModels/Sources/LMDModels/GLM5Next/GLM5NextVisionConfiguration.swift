//
//  GLM5NextVisionConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

enum GLM5ImageGrid {
  static let channels = 3
  static let temporal = 2
  static let merge = 2
  static let mergedArea = merge * merge
  static let maxPatch = 14
}

// MARK: - GLM5NextVisionConfiguration

public struct GLM5NextVisionConfiguration: Decodable, Sendable {
  public let language: GLM5NextConfiguration
  public let vision: GlmOcrConfiguration.VisionConfiguration
  public let projectionIntermediateSize: Int
  public let limit: Float
  public let imageTokenId: Int
  public let imageStartTokenId: Int
  public let imageEndTokenId: Int
  public let videoTokenId: Int
  public let videoStartTokenId: Int
  public let videoEndTokenId: Int

  private enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case vision = "vision_config"
    case imageTokenId = "image_token_id"
    case imageStartTokenId = "image_start_token_id"
    case imageEndTokenId = "image_end_token_id"
    case videoTokenId = "video_token_id"
    case videoStartTokenId = "video_start_token_id"
    case videoEndTokenId = "video_end_token_id"
    case languageOnly = "language_model_only"
  }

  private enum TowerKeys: String, CodingKey {
    case type = "model_type"
    case activation = "hidden_act"
    case bias = "attention_bias"
    case intermediate = "projection_intermediate_size"
    case limit = "swiglu_limit"
  }

  public var markers: [String: Int] {
    [
      "<|begin_of_image|>": imageStartTokenId, "<|image|>": imageTokenId,
      "<|end_of_image|>": imageEndTokenId, "<|begin_of_video|>": videoStartTokenId,
      "<|video|>": videoTokenId, "<|end_of_video|>": videoEndTokenId,
    ]
  }

  public init(from decoder: Decoder) throws {
    language = try GLM5NextConfiguration(from: decoder)
    try language.validateModelConfiguration()
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    let tower = try fields.nestedContainer(keyedBy: TowerKeys.self, forKey: .vision)
    vision = try fields.decode(GlmOcrConfiguration.VisionConfiguration.self, forKey: .vision)
    projectionIntermediateSize = try tower.decode(Int.self, forKey: .intermediate)
    limit = try tower.decode(Float.self, forKey: .limit)
    imageTokenId = try fields.decode(Int.self, forKey: .imageTokenId)
    imageStartTokenId = try fields.decode(Int.self, forKey: .imageStartTokenId)
    imageEndTokenId = try fields.decode(Int.self, forKey: .imageEndTokenId)
    videoTokenId = try fields.decode(Int.self, forKey: .videoTokenId)
    videoStartTokenId = try fields.decode(Int.self, forKey: .videoStartTokenId)
    videoEndTokenId = try fields.decode(Int.self, forKey: .videoEndTokenId)
    let maxDepth = 24
    let maxWidth = 1_024
    let maxIntermediate = 4_096
    let maxProjection = 10_240
    let rotaryAlignment = 4
    guard try fields.decode(String.self, forKey: .modelType) == "glm5_next",
      try fields.decodeIfPresent(Bool.self, forKey: .languageOnly) != true,
      try tower.decode(String.self, forKey: .type) == "glm5_next_vision",
      try tower.decode(String.self, forKey: .activation) == "silu",
      try tower.decode(Bool.self, forKey: .bias),
      (1...maxDepth).contains(vision.depth), (1...maxWidth).contains(vision.hiddenSize),
      (1...maxIntermediate).contains(vision.intermediateSize),
      (1...maxProjection).contains(projectionIntermediateSize),
      vision.outHiddenSize == language.text.hiddenSize, vision.inChannels == GLM5ImageGrid.channels,
      vision.numHeads > 0, vision.hiddenSize.isMultiple(of: vision.numHeads),
      (vision.hiddenSize / vision.numHeads).isMultiple(of: rotaryAlignment),
      (1...GLM5ImageGrid.maxPatch).contains(vision.patchSize),
      vision.temporalPatchSize == GLM5ImageGrid.temporal,
      vision.spatialMergeSize == GLM5ImageGrid.merge, vision.rmsNormEps > 0, limit > 0,
      Set(markers.values).count == markers.count,
      markers.values.allSatisfy({ (0..<language.text.vocabulary).contains($0) })
    else { throw VLMError.processing("Check the GLM-5 Next vision tower and media tokens.") }
  }

  public func validate(tokenizer: any Tokenizer) throws {
    for (name, id) in markers {
      guard tokenizer.convertTokenToId(name) == id, tokenizer.convertIdToToken(id) == name,
        tokenizer.unknownTokenId != id,
        tokenizer.encode(text: name, addSpecialTokens: false) == [id]
      else { throw VLMError.processing("The GLM-5 Next tokenizer does not match \(name).") }
    }
  }

  /// Published safetensors use channel-first convolution kernels.
  public var tensorShapes: [String: [Int]] {
    let width = vision.hiddenSize
    let output = vision.outHiddenSize
    let patch = vision.patchSize
    let merge = vision.spatialMergeSize
    let inner = vision.intermediateSize
    let attentionProjections = 3
    let head = width / vision.numHeads
    var shapes: [String: [Int]] = [
      "patch_embed.proj.weight": [
        width, vision.inChannels, vision.temporalPatchSize, patch, patch,
      ],
      "patch_embed.proj.bias": [width],
      "downsample.weight": [output, width, merge, merge],
      "downsample.bias": [output],
      "post_layernorm.weight": [width],
      "merger.proj.weight": [output, output],
      "merger.post_projection_norm.weight": [output],
      "merger.post_projection_norm.bias": [output],
      "merger.gate_proj.weight": [projectionIntermediateSize, output],
      "merger.up_proj.weight": [projectionIntermediateSize, output],
      "merger.down_proj.weight": [output, projectionIntermediateSize],
    ]
    for index in 0..<vision.depth {
      let prefix = "blocks.\(index)."
      for norm in ["norm1", "norm2"] { shapes[prefix + norm + ".weight"] = [width] }
      for norm in ["q_norm", "k_norm"] {
        shapes[prefix + "attn." + norm + ".weight"] = [head]
      }
      for (path, rows, columns) in [
        ("attn.qkv", attentionProjections * width, width), ("attn.proj", width, width),
        ("mlp.gate_proj", inner, width), ("mlp.up_proj", inner, width),
        ("mlp.down_proj", width, inner),
      ] {
        shapes[prefix + path + ".weight"] = [rows, columns]
        shapes[prefix + path + ".bias"] = [rows]
      }
    }
    return Dictionary(uniqueKeysWithValues: shapes.map { ("model.visual." + $0.key, $0.value) })
  }
}
