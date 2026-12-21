//
//  Qwen35MoEDraft.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM

/// These two noncausal drafts share the Qwen3.5 hybrid cache and use an embedding-only mask.
public enum Qwen35MoEDraft: Sendable {
  case ornith
  case qwen36

  static let vocabulary = 248_320
  static let theta: Float = 10_000_000
  static let ornithWidth = 3_072
  static let ornithLayers = 48
  static let qwenWidth = 2_048
  static let qwenLayers = 40
  private static let context = 262_144
  private static let rotaryFraction: Float = 0.25
  private static let experts = 256
  private static let topK = 8
  private static let keyHeads = 2
  private static let headWidth = 256
  private static let linearHeads = 16
  private static let linearWidth = 128
  private static let kernel = 4
  private static let fullAttentionInterval = 4
  private static let qwenHeads = 16
  private static let qwenValueHeads = 32
  private static let qwenIntermediate = 512
  private static let ornithHeads = 32
  private static let ornithValueHeads = 64
  private static let ornithIntermediate = 1_024

  public static func supportsLayerCount(_ count: Int64) -> Bool {
    count == qwenLayers || count == ornithLayers
  }

  public init?(_ text: Qwen35TextConfiguration) {
    guard ["qwen3_5_moe", "qwen3_5_moe_text"].contains(text.modelType),
      text.maxPositionEmbeddings == Self.context,
      text.ropeTheta == Self.theta, text.partialRotaryFactor == Self.rotaryFraction,
      text.vocabularySize == Self.vocabulary, text.numExperts == Self.experts,
      text.numExpertsPerTok == Self.topK,
      text.kvHeads == Self.keyHeads, text.headDim == Self.headWidth, !text.tieWordEmbeddings,
      text.linearNumKeyHeads == Self.linearHeads, text.linearKeyHeadDim == Self.linearWidth,
      text.linearValueHeadDim == Self.linearWidth, text.linearConvKernelDim == Self.kernel,
      text.sharedExpertIntermediateSize == text.moeIntermediateSize,
      text.resolvedLayerTypes.enumerated().allSatisfy({ index, kind in
        kind
          == ((index + 1).isMultiple(of: Self.fullAttentionInterval)
            ? "full_attention" : "linear_attention")
      })
    else { return nil }
    switch (
      text.hiddenLayers, text.hiddenSize, text.attentionHeads,
      text.linearNumValueHeads, text.moeIntermediateSize
    )
    {
    case (
      Self.qwenLayers, Self.qwenWidth, Self.qwenHeads, Self.qwenValueHeads, Self.qwenIntermediate
    ): self = .qwen36
    case (
      Self.ornithLayers, Self.ornithWidth, Self.ornithHeads, Self.ornithValueHeads,
      Self.ornithIntermediate
    ): self = .ornith
    default: return nil
    }
  }

  public init?(target: Data) throws {
    let config = try JSONDecoder().decode(Qwen35Configuration.self, from: target)
    // The factory registers the MoE wrapper. Only its nested text config can use the suffix.
    guard config.modelType == "qwen3_5_moe" else { return nil }
    self.init(config.textConfig)
  }

  /// An explicit native text pair uses a dedicated tokenizer token for draft noise.
  public static let explicitMaskToken = "<|mask|>"

  public static func supportsExplicitNativeTarget(_ target: Data) throws -> Bool {
    struct Architecture: Decodable {
      let modelType: String

      enum CodingKeys: String, CodingKey { case modelType = "model_type" }
    }
    let decoder = JSONDecoder()
    guard try decoder.decode(Architecture.self, from: target).modelType == "qwen3_5_moe" else {
      return false
    }
    return supportsExplicitNativeTarget(
      try decoder.decode(Qwen35Configuration.self, from: target).textConfig)
  }

  public static func supportsExplicitNativeTarget(_ text: Qwen35TextConfiguration) -> Bool {
    let minimumVocabulary = 2
    return ["qwen3_5_moe", "qwen3_5_moe_text"].contains(text.modelType)
      && (minimumVocabulary..<Self.vocabulary).contains(text.vocabularySize)
      && text.numExperts > 0 && (1...text.numExperts).contains(text.numExpertsPerTok)
      && text.moeIntermediateSize > 0 && text.sharedExpertIntermediateSize > 0
      && text.resolvedLayerTypes.contains("linear_attention")
      && text.resolvedLayerTypes.contains("full_attention")
  }

  public var identifier: String {
    switch self {
    case .qwen36: "incoai/Qwen3.6-35B-A3B-DFlash2"
    case .ornith: "incoai/Ornith-1.5-122B-DFlash2"
    }
  }

  public func automaticReference(for target: String) -> String? {
    // Qwen3.5-35B and Qwen3.6-35B publish identical text dimensions.
    guard self == .qwen36 else { return identifier }
    let name = (target as NSString).lastPathComponent.lowercased()
    let base = "qwen3.6-35b-a3b"
    guard
      name == base || name == base + ".gguf" || name.hasPrefix(base + "-")
        || name.hasPrefix(base + "_")
    else { return nil }
    return identifier
  }
}
