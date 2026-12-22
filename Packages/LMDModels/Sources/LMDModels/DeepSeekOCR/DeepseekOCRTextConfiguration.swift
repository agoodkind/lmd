//
//  DeepseekOCRTextConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

// MARK: - DeepseekOCRTextConfiguration
struct DeepseekOCRTextConfiguration: Decodable, Sendable {
  let text: DeepseekV2Configuration
  let attention: LlamaConfiguration
  var width: Int { text.hiddenSize }
  var vocabulary: Int { text.vocabSize }
  var context: Int { text.maxPositionEmbeddings }
  var layers: Int { text.numHiddenLayers }
  var heads: Int { text.numKeyValueHeads }
  var headDim: Int { text.hiddenSize / text.numAttentionHeads }
  var experts: Int { text.nRoutedExperts ?? 0 }
  var intermediate: Int { text.intermediateSize }
  var expertIntermediate: Int { text.moeIntermediateSize }
  var activeExperts: Int { text.numExpertsPerTok ?? 0 }
  var sharedExperts: Int { text.nSharedExperts ?? 0 }

  private enum Limits {
    static let referenceWindow = 1...128
    static let fullContext = 8_192
    static let extendedContext = 32_768
    static let layers = 1...12
    static let width = 1...1_280
    static let intermediate = 1...6_848
    static let expertWidth = 1...896
    static let vocabulary = 3...129_280
    static let sharedExperts = 1...2
    static let rotaryPair = 2
    static let routedExperts = 1...64
  }

  private enum Key: String, CodingKey {
    case mla = "use_mla"
    case bos = "bos_token_id"
    case eos = "eos_token_id"
    case scoring = "scoring_func"
    case normalized = "norm_topk_prob"
    case rank = "kv_lora_rank"
    case traditional = "rope_traditional"
    case slidingWindow = "sliding_window"
    case slidingWindowSize = "sliding_window_size"
  }

  static func validateFullAttention(_ decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: Key.self)
    guard try fields.decodeIfPresent(Int.self, forKey: .slidingWindow) == nil,
      try fields.decodeIfPresent(Int.self, forKey: .slidingWindowSize) == nil
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use a full-attention DeepSeek-OCR checkpoint.")
    }
  }

  init(from decoder: Decoder) throws {
    try self.init(from: decoder, referenceWindow: nil)
  }

  static func referenceWindow(in decoder: Decoder) throws -> Int? {
    let fields = try decoder.container(keyedBy: Key.self)
    let window = try fields.decodeIfPresent(Int.self, forKey: .slidingWindow)
    let size = try fields.decodeIfPresent(Int.self, forKey: .slidingWindowSize)
    guard window == nil || size == nil || window == size else {
      throw ModelFactoryError.invalidConfiguration(
        "Match the Unlimited-OCR sliding window fields.")
    }
    return window ?? size
  }

  init(from decoder: Decoder, referenceWindow: Int?) throws {
    if let referenceWindow {
      guard Limits.referenceWindow.contains(referenceWindow),
        try Self.referenceWindow(in: decoder) == referenceWindow
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Match the Unlimited-OCR decoder window to its checkpoint.")
      }
    } else {
      try Self.validateFullAttention(decoder)
    }
    let fields = try decoder.container(keyedBy: Key.self)
    let settings = try DeepseekV2Configuration(from: decoder)
    let maximumContext = referenceWindow == nil ? Limits.fullContext : Limits.extendedContext
    let expectedValueWidth =
      referenceWindow == nil ? 0 : settings.hiddenSize / max(1, settings.numAttentionHeads)
    guard try fields.decode(Bool.self, forKey: .mla) == false,
      try fields.decodeIfPresent(Int.self, forKey: .rank) == nil,
      try fields.decode(Int.self, forKey: .bos) == 0,
      try fields.decode(Int.self, forKey: .eos) == 1,
      (try fields.decodeIfPresent(String.self, forKey: .scoring) ?? "softmax") == "softmax",
      try fields.decodeIfPresent(Bool.self, forKey: .normalized) != true,
      settings.qLoraRank == nil, settings.qkNopeHeadDim == 0, settings.qkRopeHeadDim == 0,
      settings.vHeadDim == expectedValueWidth,
      settings.topkMethod == "greedy", settings.moeLayerFreq > 0, settings.ropeScaling == nil,
      !settings.attentionBias, try fields.decodeIfPresent(Bool.self, forKey: .traditional) != true,
      settings.rmsNormEps > 0, settings.ropeTheta > 0,
      settings.routedScalingFactor.isFinite, settings.routedScalingFactor > 0,
      Limits.layers.contains(settings.numHiddenLayers),
      (0..<settings.numHiddenLayers).contains(settings.firstKDenseReplace),
      Limits.width.contains(settings.hiddenSize),
      Limits.intermediate.contains(settings.intermediateSize),
      Limits.expertWidth.contains(settings.moeIntermediateSize),
      Limits.vocabulary.contains(settings.vocabSize),
      (1...maximumContext).contains(settings.maxPositionEmbeddings),
      settings.numAttentionHeads > 0, settings.numKeyValueHeads == settings.numAttentionHeads,
      settings.hiddenSize.isMultiple(of: settings.numAttentionHeads),
      (settings.hiddenSize / settings.numAttentionHeads).isMultiple(of: Limits.rotaryPair),
      let routedCount = settings.nRoutedExperts, Limits.routedExperts.contains(routedCount),
      let shared = settings.nSharedExperts, Limits.sharedExperts.contains(shared),
      let active = settings.numExpertsPerTok, (1...routedCount).contains(active)
    else {
      throw ModelFactoryError.invalidConfiguration(
        referenceWindow == nil
          ? "Expected a non-MLA DeepSeek-OCR v1 decoder."
          : "Check the non-MLA Unlimited-OCR decoder metadata.")
    }
    text = settings
    attention = LlamaConfiguration(
      hiddenSize: settings.hiddenSize,
      hiddenLayers: settings.numHiddenLayers,
      intermediateSize: settings.intermediateSize,
      attentionHeads: settings.numAttentionHeads,
      rmsNormEps: settings.rmsNormEps,
      vocabularySize: settings.vocabSize,
      kvHeads: settings.numKeyValueHeads,
      maxPositionEmbeddings: settings.maxPositionEmbeddings,
      ropeTheta: settings.ropeTheta,
      ropeTraditional: false,
      tieWordEmbeddings: false)
  }

  func routed(_ layer: Int) -> Bool {
    layer >= text.firstKDenseReplace && layer.isMultiple(of: text.moeLayerFreq)
  }
}

// MARK: - DeepseekOCRLayer

private final class DeepseekOCRLayer: Module {
  @ModuleInfo(key: "self_attn") var attention: LlamaAttention
  @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
  let mlp: any UnaryLayer

  init(_ config: DeepseekOCRTextConfiguration, index: Int) {
    _attention.wrappedValue = LlamaAttention(config.attention)
    _inputNorm.wrappedValue = RMSNorm(dimensions: config.width, eps: config.text.rmsNormEps)
    _postNorm.wrappedValue = RMSNorm(dimensions: config.width, eps: config.text.rmsNormEps)
    mlp = config.text.makeMLP(routed: config.routed(index))
  }

  func callAsFunction(
    _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
  ) -> MLXArray {
    let hidden = x + attention(inputNorm(x), mask: mask, cache: cache)
    return hidden + mlp(postNorm(hidden))
  }
}

// MARK: - DeepseekOCRBackbone

final class DeepseekOCRBackbone: Module {
  @ModuleInfo(key: "embed_tokens") private(set) var embedding: Embedding
  private let layers: [DeepseekOCRLayer]
  private let norm: RMSNorm
  var loraLayers: [Module] { layers }

  init(_ config: DeepseekOCRTextConfiguration) {
    _embedding.wrappedValue = Embedding(embeddingCount: config.vocabulary, dimensions: config.width)
    layers = (0..<config.layers).map { DeepseekOCRLayer(config, index: $0) }
    norm = RMSNorm(dimensions: config.width, eps: config.text.rmsNormEps)
  }

  func callAsFunction(_ embeddings: MLXArray, cache: [KVCache]?) -> MLXArray {
    let mask = createAttentionMask(h: embeddings, cache: cache?.first)
    var hidden = embeddings
    for (index, layer) in layers.enumerated() {
      hidden = layer(hidden, mask: mask, cache: cache?[index])
    }
    return norm(hidden)
  }
}
