//
//  Qwen4ExpConfiguration+Checkpoint.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDWeights
import MLXLMCommon

extension Qwen4ExpConfiguration {
  public static let dflash2Draft = "incoai/Qwen3.8-Flash-Next-DFlash2"

  public static func validateVisionText(_ data: Data) throws {
    // Validate the shared Qwen4 geometry before constructing any embedding tables.
    _ = try Qwen4MoEConfiguration.decode(data, using: .json5())
    let config = try JSONDecoder.json5().decode(Self.self, from: data)
    try config.validateModelConfiguration()
    try config.validateGates()
  }

  private func validateGates() throws {
    guard text.hiddenAct == "silu", text.outputGateType == "sigmoid" else {
      throw ModelFactoryError.invalidConfiguration("Flash-Next requires SiLU and sigmoid gates.")
    }
  }
}

// MARK: - FlashNextDraft

/// The catalog checks a checkpoint before loading weights. The server checks the loaded decoder.
public struct FlashNextDraft: Decodable {
  private let text: Qwen4ExpTextConfiguration
  private let limit: Int?

  public init(from decoder: Decoder) throws {
    let configuration = try Qwen4ExpConfiguration(from: decoder)
    try configuration.validateModelConfiguration()
    text = configuration.text
    limit = try Context(from: decoder).limit
  }

  public init(target: Qwen4ExpModel, limit: Int?) {
    text = target.configuration
    self.limit = limit
  }

  private struct Text: Decodable {
    let modelType: String?
    let maxPositionEmbeddings: Int?

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case maxPositionEmbeddings = "max_position_embeddings"
    }
  }

  public struct Context: Decodable {
    private let modelType: String?
    private let text: Text?

    private enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case text = "text_config"
    }

    public var limit: Int? {
      guard modelType == "qwen4_exp", text?.modelType == "qwen4_exp_text" else { return nil }
      return text?.maxPositionEmbeddings
    }
  }

  private enum FlashNext {
    static let width = 2_560
    static let depth = 48
    static let vocabulary = 248_320
    static let streamCount = 4
    static let projectionRank = 320
    static let pleLayer = 2
    static let pleKernel = 4
    static let ngramSize = 3
    static let headsPerNgram = 8
    static let ngramVocabulary = 20_000_000
    static let seed = 1_234
    static let eosToken = 248_044
    static let attentionHeads = 24
    static let kvHeads = 2
    static let headDim = 256
    static let indexerBudget = 2_048
    static let compression = 4
    static let indexerHeadDim = 128
    static let indexerHeads = 4
    static let keyHeads = 16
    static let valueHeads = 48
    static let linearHeadDim = 128
    static let kernel = 4
    static let experts = 512
    static let topK = 10
    static let expertWidth = 640
    static let theta: Float = 10_000_000
    static let partial: Float = 0.25
    static let maxContext = 262_144
    static let interval = 4
  }

  // Only the released architecture has a trained draft for the completed layers.
  public var dflash2ContextLength: Int? {
    guard text.hcCount == FlashNext.streamCount, text.hiddenSize == FlashNext.width,
      text.hiddenLayers == FlashNext.depth,
      text.vocabularySize == FlashNext.vocabulary, text.hcLowrank == FlashNext.projectionRank,
      limit == FlashNext.maxContext, !text.tieWordEmbeddings,
      matchesEmbedding, matchesAttention, matchesLinearAttention, matchesExperts
    else { return nil }
    return limit
  }

  // Reduced checkpoints require an explicit draft with its own mask token.
  public var explicitNativeDFlash2ContextLength: Int? {
    let minimumVocabulary = 2
    guard text.hcCount == FlashNext.streamCount,
      (minimumVocabulary..<FlashNext.vocabulary).contains(text.vocabularySize),
      text.hiddenSize > 0, text.hcLowrank > 0, !text.pleLayerIds.isEmpty,
      text.layerTypes.contains("linear_attention"), text.layerTypes.contains("full_attention"),
      text.kvHeads > 0, text.attentionHeads >= text.kvHeads,
      text.attentionHeads.isMultiple(of: text.kvHeads), text.headDim > 0,
      let context = limit, (1...Int(Int32.max)).contains(context)
    else { return nil }
    return context
  }

  private var matchesEmbedding: Bool {
    text.pleLayerIds == [FlashNext.pleLayer] && text.pleEmbedDim == FlashNext.width
      && text.pleConvKernelSize == FlashNext.pleKernel && text.ngramSize == FlashNext.ngramSize
      && text.headsPerNgram == FlashNext.headsPerNgram
      && text.ngramVocabSizeBase == FlashNext.ngramVocabulary
      && text.seed == FlashNext.seed && text.eosTokenId == FlashNext.eosToken
  }

  private var matchesAttention: Bool {
    text.attentionHeads == FlashNext.attentionHeads && text.kvHeads == FlashNext.kvHeads
      && text.headDim == FlashNext.headDim && text.indexerBudget == FlashNext.indexerBudget
      && text.indexerCompressRatio == FlashNext.compression
      && text.indexerHeadDim == FlashNext.indexerHeadDim
      && text.indexerHeads == FlashNext.indexerHeads
      && text.indexerKVHeads == 1 && text.ropeTheta == FlashNext.theta
      && text.partialRotaryFactor == FlashNext.partial && text.layerTypes.count == FlashNext.depth
      && text.layerTypes.enumerated().allSatisfy { index, kind in
        kind
          == ((index + 1).isMultiple(of: FlashNext.interval)
            ? "full_attention" : "linear_attention")
      }
  }

  private var matchesLinearAttention: Bool {
    text.linearNumKeyHeads == FlashNext.keyHeads && text.linearNumValueHeads == FlashNext.valueHeads
      && text.linearKeyHeadDim == FlashNext.linearHeadDim
      && text.linearValueHeadDim == FlashNext.linearHeadDim
      && text.linearConvKernelDim == FlashNext.kernel && text.outputGateType == "sigmoid"
  }

  private var matchesExperts: Bool {
    text.numExperts == FlashNext.experts && text.numExpertsPerTok == FlashNext.topK
      && text.moeIntermediateSize == FlashNext.expertWidth
      && text.sharedExpertIntermediateSize == FlashNext.expertWidth
      && text.hiddenAct == "silu"
  }
}
