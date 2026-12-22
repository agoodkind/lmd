//
//  Glm4VConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import MLXVLM

enum Glm4VLimits {
  static let halves = 2
  static let headAxis = 2
  static let widthIndex = 2
  static let minimumExperts = 2
  static let expertProjections = 3
  static let context = 131_072
  static let vocabulary = 151_552
  static let hidden = 4_096
  static let expertWidth = 13_696
  static let imagePixels = 9_633_792
  static let visionWidth = 1_536
  static let imageSide = 336
  static let headDimension = 128
  static let moeHeads = 96
  static let moeLayers = 46
  static let denseLayers = 40
  static let denseHeads = 32
  static let minimumSide = 28
  static let visionDepth = 24
  static let patch = 14
  static let visionHeads = 12
  static let rotaryGroup = 4
  static let channels = 3
  static let merge = 2
  static let rotaryFactor: Float = 0.5
  static let maxShared = 8
  static let maxExperts = 128
  static let patchesPerToken = 4
  static let delimiters = 2
  static let outerTap = 2
  static let matrixRank = 2
  static let temporal = 2
  static let axes = 3
  static let maxFrame = 8_192
  static let patchElements = channels * temporal * patch * patch
  static let frameSizes = merge...maxFrame
}

// MARK: - Glm4VConfiguration

public struct Glm4VConfiguration: Decodable, Sendable {
  struct Rope: Codable, Sendable {
    let ropeType: String
    let mropeSection: [Int]
    let ropeTheta: Float?
    let partialRotaryFactor: Float?

    enum CodingKeys: String, CodingKey {
      case ropeType = "rope_type"
      case mropeSection = "mrope_section"
      case ropeTheta = "rope_theta"
      case partialRotaryFactor = "partial_rotary_factor"
    }
  }

  struct Text: Decodable, Sendable {
    let modelType: String
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int?
    let vocabSize: Int
    let maxPositionEmbeddings: Int
    let rmsNormEps: Float
    let hiddenAct: String
    let attentionBias: Bool
    let tieWordEmbeddings: CheckpointFlag?
    let nRoutedExperts: Int?
    let useQkNorm: CheckpointFlag?
    let qkLayernorm: CheckpointFlag?
    let quantization: JSONValue?
    let quantizationConfig: JSONValue?
    let ropeParameters: Rope?
    let ropeScaling: Rope?
    let ropeTheta: Float?
    let partialRotaryFactor: Float?
    let eosTokenId: [Int]

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case hiddenSize = "hidden_size"
      case intermediateSize = "intermediate_size"
      case numHiddenLayers = "num_hidden_layers"
      case numAttentionHeads = "num_attention_heads"
      case numKeyValueHeads = "num_key_value_heads"
      case headDim = "head_dim"
      case vocabSize = "vocab_size"
      case maxPositionEmbeddings = "max_position_embeddings"
      case rmsNormEps = "rms_norm_eps"
      case hiddenAct = "hidden_act"
      case attentionBias = "attention_bias"
      case tieWordEmbeddings = "tie_word_embeddings"
      case nRoutedExperts = "n_routed_experts"
      case useQkNorm = "use_qk_norm"
      case qkLayernorm = "qk_layernorm"
      case quantization
      case quantizationConfig = "quantization_config"
      case ropeParameters = "rope_parameters"
      case ropeScaling = "rope_scaling"
      case ropeTheta = "rope_theta"
      case partialRotaryFactor = "partial_rotary_factor"
      case eosTokenId = "eos_token_id"
    }
  }

  private struct Vision: Decodable {
    let modelType: String
    let imageSize: Int
    let attentionBias: Bool
    let hiddenAct: String

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case imageSize = "image_size"
      case attentionBias = "attention_bias"
      case hiddenAct = "hidden_act"
    }
  }

  private struct Metadata: Decodable {
    let modelType: String
    let architectures: [String]
    let textConfig: Text
    let visionConfig: Vision
    let imageTokenId: Int
    let videoTokenId: Int
    let imageStartTokenId: Int
    let imageEndTokenId: Int
    let videoStartTokenId: Int?
    let videoEndTokenId: Int?
    let tieWordEmbeddings: CheckpointFlag?
    let quantization: JSONValue?
    let quantizationConfig: JSONValue?
    let vocabSize: Int?
    let hiddenSize: Int?

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case architectures
      case textConfig = "text_config"
      case visionConfig = "vision_config"
      case imageTokenId = "image_token_id"
      case videoTokenId = "video_token_id"
      case imageStartTokenId = "image_start_token_id"
      case imageEndTokenId = "image_end_token_id"
      case videoStartTokenId = "video_start_token_id"
      case videoEndTokenId = "video_end_token_id"
      case tieWordEmbeddings = "tie_word_embeddings"
      case quantization
      case quantizationConfig = "quantization_config"
      case vocabSize = "vocab_size"
      case hiddenSize = "hidden_size"
    }
  }

  private enum Key: String, CodingKey { case visionConfig = "vision_config" }

  let text: Text
  let imageSize: Int
  let backbone: GlmOcrConfiguration
  var vision: GlmOcrConfiguration.VisionConfiguration { backbone.visionConfiguration }
  var sections: [Int] { backbone.textConfiguration.ropeParameters.mropeSection }
  var theta: Float { backbone.textConfiguration.ropeTheta }
  var headDimension: Int { backbone.textConfiguration.headDim }
  var modelType: String { backbone.baseConfiguration.modelType }
  let videoMarkers: Set<Int>
  public var imageTokenId: Int { backbone.baseConfiguration.imageTokenId }
  public var imageStartTokenId: Int { backbone.baseConfiguration.imageStartTokenId }
  public let imageEndTokenId: Int
  public var maxPositionEmbeddings: Int { text.maxPositionEmbeddings }

  public init(from decoder: Decoder) throws {
    try self.init(from: decoder, moe: false)
  }

  init(from decoder: Decoder, moe: Bool) throws {
    let metadata = try Metadata(from: decoder)
    let decoded = metadata.textConfig
    let family = moe ? "glm4v_moe" : "glm4v"
    try Self.validate(metadata, moe: moe, family: family)
    let visionType = moe ? "glm4v_moe" : "glm4v_vision"
    text = decoded
    let head = try Self.headWidth(decoded, moe: moe)
    guard (decoded.ropeParameters == nil) != (decoded.ropeScaling == nil),
      let rope = decoded.ropeParameters ?? decoded.ropeScaling, rope.ropeType == "default",
      let factor = rope.partialRotaryFactor ?? decoded.partialRotaryFactor,
      factor == Glm4VLimits.rotaryFactor,
      let base = rope.ropeTheta ?? decoded.ropeTheta, base > 0,
      head.isMultiple(of: Glm4VLimits.rotaryGroup),
      rope.mropeSection.count == Glm4VLimits.axes,
      rope.mropeSection.allSatisfy({ (1...head).contains($0) }),
      rope.mropeSection.reduce(0, +) == head / Glm4VLimits.rotaryGroup
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check GLM-4V rotary dimensions and sections.")
    }
    let normalized = Rope(
      ropeType: rope.ropeType,
      mropeSection: rope.mropeSection,
      ropeTheta: base,
      partialRotaryFactor: factor)
    imageSize = metadata.visionConfig.imageSize
    let tower = try Self.visionTower(
      decoder,
      details: metadata.visionConfig,
      family: visionType,
      width: decoded.hiddenSize)
    imageEndTokenId = metadata.imageEndTokenId
    let videos =
      [metadata.videoStartTokenId, metadata.videoEndTokenId].compactMap(\.self)
      + [metadata.videoTokenId]
    videoMarkers = Set(videos)
    let markers =
      videos + [
        metadata.imageTokenId, metadata.imageStartTokenId, metadata.imageEndTokenId,
      ]
    guard Set(markers).count == markers.count, !decoded.eosTokenId.isEmpty,
      Set(markers).isDisjoint(with: decoded.eosTokenId),
      (markers + decoded.eosTokenId).allSatisfy({ (0..<decoded.vocabSize).contains($0) })
    else {
      throw ModelFactoryError.invalidConfiguration("Check GLM-4V image, video and stop IDs.")
    }
    let settings = Backbone(metadata: metadata, vision: tower, head: head, rope: normalized)
    backbone = try JSONDecoder().decode(
      GlmOcrConfiguration.self, from: JSONEncoder().encode(settings))
  }

  private static func validate(_ metadata: Metadata, moe: Bool, family: String) throws {
    let decoded = metadata.textConfig
    let architecture =
      moe ? "Glm4vMoeForConditionalGeneration" : "Glm4vForConditionalGeneration"
    let textType = moe ? "glm4v_moe_text" : "glm4v_text"
    guard metadata.modelType == family, metadata.architectures == [architecture],
      metadata.quantization == nil, metadata.quantizationConfig == nil,
      metadata.tieWordEmbeddings?.value != true, decoded.tieWordEmbeddings?.value != true,
      metadata.vocabSize == nil || metadata.vocabSize == decoded.vocabSize,
      metadata.hiddenSize == nil || metadata.hiddenSize == decoded.hiddenSize,
      decoded.modelType == textType, decoded.hiddenAct == "silu",
      decoded.attentionBias, decoded.rmsNormEps > 0,
      (1...(moe ? Glm4VLimits.moeLayers : Glm4VLimits.denseLayers)).contains(
        decoded.numHiddenLayers),
      (1...Glm4VLimits.hidden).contains(decoded.hiddenSize),
      (1...Glm4VLimits.expertWidth).contains(decoded.intermediateSize),
      (1...Glm4VLimits.vocabulary).contains(decoded.vocabSize),
      (1...Glm4VLimits.context).contains(decoded.maxPositionEmbeddings),
      (1...(moe ? Glm4VLimits.moeHeads : Glm4VLimits.denseHeads)).contains(
        decoded.numAttentionHeads), decoded.numKeyValueHeads > 0,
      decoded.numAttentionHeads.isMultiple(of: decoded.numKeyValueHeads)
    else {
      throw ModelFactoryError.invalidConfiguration(
        moe
          ? "Choose an unfused floating-point GLM-4.5V checkpoint."
          : "Choose a dense floating-point GLM-4V checkpoint.")
    }
  }

  private static func visionTower(
    _ decoder: Decoder,
    details: Vision,
    family: String,
    width: Int
  ) throws -> GlmOcrConfiguration.VisionConfiguration {
    let fields = try decoder.container(keyedBy: Key.self)
    let tower = try fields.decode(
      GlmOcrConfiguration.VisionConfiguration.self, forKey: .visionConfig)
    guard details.modelType == family, !details.attentionBias,
      details.hiddenAct == "silu",
      (1...Glm4VLimits.visionDepth).contains(tower.depth),
      (1...Glm4VLimits.visionWidth).contains(tower.hiddenSize),
      (1...Glm4VLimits.visionHeads).contains(tower.numHeads),
      tower.hiddenSize.isMultiple(of: tower.numHeads),
      (tower.hiddenSize / tower.numHeads).isMultiple(of: Glm4VLimits.rotaryGroup),
      tower.inChannels == Glm4VLimits.channels, tower.patchSize == Glm4VLimits.patch,
      tower.temporalPatchSize == Glm4VLimits.temporal, tower.spatialMergeSize == Glm4VLimits.merge,
      (Glm4VLimits.minimumSide...Glm4VLimits.imageSide).contains(details.imageSize),
      details.imageSize.isMultiple(of: tower.patchSize),
      tower.outHiddenSize == width, (1...Glm4VLimits.expertWidth).contains(tower.intermediateSize),
      tower.rmsNormEps > 0
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check GLM-4V vision and projector dimensions.")
    }
    return tower
  }

  private static func headWidth(_ decoded: Text, moe: Bool) throws -> Int {
    if moe {
      guard let declaredHead = decoded.headDim,
        (Glm4VLimits.rotaryGroup...Glm4VLimits.headDimension).contains(declaredHead),
        decoded.nRoutedExperts != nil, decoded.useQkNorm?.value == false,
        decoded.qkLayernorm?.value != true,
        decoded.quantization == nil, decoded.quantizationConfig == nil,
        decoded.ropeScaling != nil, decoded.ropeParameters == nil
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Check GLM-4.5V MoE heads, rotary metadata, and weight precision.")
      }
      return declaredHead
    }
    let inferred = decoded.hiddenSize / decoded.numAttentionHeads
    guard decoded.nRoutedExperts == nil,
      decoded.hiddenSize.isMultiple(of: decoded.numAttentionHeads),
      decoded.headDim == nil || decoded.headDim == inferred
    else {
      throw ModelFactoryError.invalidConfiguration("Check dense GLM-4V attention heads.")
    }
    return inferred
  }

}

// MARK: - Glm4VConfiguration

extension Glm4VConfiguration {
  public func validate(processor: GlmOcrProcessorConfiguration) throws {
    let imageClass: String
    switch processor.processorClass {
    case "Glm4vProcessor": imageClass = "Glm4vImageProcessor"
    case "Glm46VProcessor" where modelType == "glm4v": imageClass = "Glm46VImageProcessor"
    default:
      throw ModelFactoryError.invalidConfiguration(
        "Select the processor for the GLM-4V checkpoint.")
    }
    guard processor.imageProcessorType == imageClass, processor.doNormalize != false,
      processor.doRescale != false, processor.patchSize == vision.patchSize,
      processor.temporalPatchSize == vision.temporalPatchSize,
      processor.mergeSize == vision.spatialMergeSize,
      processor.imageMean.count == Glm4VLimits.channels, processor.imageMean.allSatisfy(\.isFinite),
      processor.imageStd.count == Glm4VLimits.channels,
      processor.imageStd.allSatisfy({ $0.isFinite && $0 > 0 }),
      processor.minPixels >= Glm4VLimits.temporal * Glm4VLimits.minimumSide
        * Glm4VLimits.minimumSide, processor.maxPixels >= processor.minPixels,
      processor.maxPixels <= Glm4VLimits.imagePixels
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the GLM-4V image processor and bounds.")
    }
  }

  // GLM-4V splits the rotary settings between the text configuration and the scaling block.
  // GLM-OCR reads them together and reads the vocabulary size from both levels.
  private struct Backbone: Encodable {
    let metadata: Metadata
    let vision: GlmOcrConfiguration.VisionConfiguration
    let head: Int
    let rope: Rope

    func encode(to encoder: any Encoder) throws {
      let text = metadata.textConfig
      var fields = encoder.container(keyedBy: Metadata.CodingKeys.self)
      try fields.encode(metadata.modelType, forKey: .modelType)
      try fields.encode(metadata.imageTokenId, forKey: .imageTokenId)
      try fields.encode(metadata.videoTokenId, forKey: .videoTokenId)
      try fields.encode(metadata.imageStartTokenId, forKey: .imageStartTokenId)
      try fields.encode(text.vocabSize, forKey: .vocabSize)
      try fields.encode(text.hiddenSize, forKey: .hiddenSize)
      try fields.encode(vision, forKey: .visionConfig)

      var language = fields.nestedContainer(keyedBy: Text.CodingKeys.self, forKey: .textConfig)
      try language.encode(text.hiddenSize, forKey: .hiddenSize)
      try language.encode(text.numHiddenLayers, forKey: .numHiddenLayers)
      try language.encode(text.intermediateSize, forKey: .intermediateSize)
      try language.encode(text.numAttentionHeads, forKey: .numAttentionHeads)
      try language.encode(text.numKeyValueHeads, forKey: .numKeyValueHeads)
      try language.encode(head, forKey: .headDim)
      try language.encode(text.vocabSize, forKey: .vocabSize)
      try language.encode(rope, forKey: .ropeParameters)
      try language.encode(text.rmsNormEps, forKey: .rmsNormEps)
      try language.encode(false, forKey: .tieWordEmbeddings)
    }
  }

  func positions(_ sampling: Glm4VPositionEmbeddings.Sampling) -> Glm4VPositionEmbeddings {
    Glm4VPositionEmbeddings(
      side: imageSize / vision.patchSize,
      width: vision.hiddenSize,
      sampling: sampling)
  }
}
