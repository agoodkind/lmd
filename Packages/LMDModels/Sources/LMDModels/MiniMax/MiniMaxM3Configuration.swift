//
//  MiniMaxM3Configuration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon

// MARK: - MiniMaxM3Configuration

/// Text geometry for the converted MiniMax M3 checkpoint.
public struct MiniMaxM3Configuration: Decodable, Sendable, ModelConfigurationValidating {
  public let modelType: String
  public let hiddenSize: Int
  public let hiddenLayers: Int
  public let vocabularySize: Int
  public let maxPositionEmbeddings: Int
  public let attentionHeads: Int
  public let kvHeads: Int
  public let headDim: Int
  public let rotaryDim: Int
  public let ropeTheta: Float
  public let indexHeads: Int
  public let indexDim: Int
  public let blockSize: Int
  public let topKBlocks: Int
  public let localBlocks: Int
  public let sparseLayers: [Bool]
  public let moeLayers: [Bool]
  public let intermediateSize: Int
  public let denseIntermediateSize: Int
  public let numExperts: Int
  public let expertsPerToken: Int
  let rmsNormEps: Float
  let alpha: Float
  let limit: Float
  let routedScalingFactor: Float

  private enum Key: String, CodingKey {
    case modelType = "model_type"
    case architectures
    case text = "text_config"
    case hidden = "hidden_size"
    case layers = "num_hidden_layers"
    case vocabulary = "vocab_size"
    case maximum = "max_position_embeddings"
    case heads = "num_attention_heads"
    case kvHeads = "num_key_value_heads"
    case headDim = "head_dim"
    case rotaryDim = "rotary_dim"
    case factor = "partial_rotary_factor"
    case theta = "rope_theta"
    case rope = "rope_parameters"
    case ropeType = "rope_type"
    case type
    case ropeScaling = "rope_scaling"
    case eps = "rms_norm_eps"
    case gemma = "use_gemma_norm"
    case qkNorm = "use_qk_norm"
    case normType = "qk_norm_type"
    case tied = "tie_word_embeddings"
    case gated = "attention_output_gate"
    case bias = "attention_bias"
    case activation = "hidden_act"
    case alpha = "swiglu_alpha"
    case beta = "swiglu_beta"
    case limit = "swiglu_limit"
    case intermediate = "intermediate_size"
    case sharedIntermediate = "shared_intermediate_size"
    case denseIntermediate = "dense_intermediate_size"
    case routed = "num_local_experts"
    case selected = "num_experts_per_tok"
    case shared = "n_shared_experts"
    case scoring = "scoring_func"
    case correction = "use_routing_bias"
    case scaling = "routed_scaling_factor"
    case moe = "moe_layer_freq"
    case mlpTypes = "mlp_layer_types"
    case layerTypes = "layer_types"
    case sparse = "sparse_attention_config"
    case enabled = "use_sparse_attention"
    case frequency = "sparse_attention_freq"
    case indexValues = "sparse_disable_index_value"
    case indexDim = "sparse_index_dim"
    case indexHeads = "sparse_num_index_heads"
    case block = "sparse_block_size"
    case topK = "sparse_topk_blocks"
    case local = "sparse_local_block"
    case initial = "sparse_init_block"
    case score = "sparse_score_type"
    case flatIndexDim = "index_head_dim"
    case flatIndexHeads = "index_n_heads"
    case flatBlock = "index_block_size"
    case flatTopK = "index_topk_blocks"
    case flatLocal = "index_local_blocks"
  }

  public init(from decoder: Decoder) throws {
    let (family, text) = try Self.textFields(decoder)
    modelType = family
    hiddenSize = try text.decode(Int.self, forKey: .hidden)
    hiddenLayers = try text.decode(Int.self, forKey: .layers)
    vocabularySize = try text.decode(Int.self, forKey: .vocabulary)
    maxPositionEmbeddings = try text.decode(Int.self, forKey: .maximum)
    attentionHeads = try text.decode(Int.self, forKey: .heads)
    kvHeads = try text.decode(Int.self, forKey: .kvHeads)
    headDim = try text.decode(Int.self, forKey: .headDim)
    rmsNormEps = try text.decode(Float.self, forKey: .eps)
    intermediateSize = try text.decode(Int.self, forKey: .intermediate)
    denseIntermediateSize = try text.decode(Int.self, forKey: .denseIntermediate)
    numExperts = try text.decode(Int.self, forKey: .routed)
    expertsPerToken = try text.decode(Int.self, forKey: .selected)
    routedScalingFactor = try text.decode(Float.self, forKey: .scaling)
    let defaultAlpha: Float = 1.702
    let defaultLimit: Float = 7
    alpha = try text.decodeIfPresent(Float.self, forKey: .alpha) ?? defaultAlpha
    limit = try text.decodeIfPresent(Float.self, forKey: .limit) ?? defaultLimit
    try Self.validateOptions(text, intermediateSize: intermediateSize)
    (ropeTheta, rotaryDim) = try Self.rotarySettings(text, headDim: headDim)
    let sparse =
      try text.contains(.sparse)
      ? text.nestedContainer(keyedBy: Key.self, forKey: .sparse) : text
    func dimension(_ key: Key, _ flat: Key, default fallback: Int? = nil) throws -> Int {
      let nestedValue = try sparse.decodeIfPresent(Int.self, forKey: key)
      let flatValue = try text.decodeIfPresent(Int.self, forKey: flat)
      guard let value = nestedValue ?? flatValue ?? fallback, flatValue == nil || flatValue == value
      else {
        throw ModelFactoryError.invalidConfiguration("Check MiniMax M3 \(key.rawValue).")
      }
      return value
    }
    indexHeads = try dimension(.indexHeads, .flatIndexHeads)
    indexDim = try dimension(.indexDim, .flatIndexDim)
    blockSize = try dimension(.block, .flatBlock)
    topKBlocks = try dimension(.topK, .flatTopK)
    localBlocks = try dimension(.local, .flatLocal, default: 1)
    moeLayers = try Self.schedule(
      text,
      text.decodeIfPresent([Int].self, forKey: .moe),
      .mlpTypes,
      "dense",
      "sparse")
    sparseLayers = try Self.schedule(
      text,
      sparse.decodeIfPresent([Int].self, forKey: .frequency),
      .layerTypes,
      "full_attention",
      "minimax_m3_sparse")
    let disabled = try sparse.decodeIfPresent([Int].self, forKey: .indexValues)
    guard try sparse.decodeIfPresent(Bool.self, forKey: .enabled) ?? true,
      try sparse.decodeIfPresent(String.self, forKey: .score) ?? "max" == "max",
      try sparse.decodeIfPresent(Int.self, forKey: .initial) ?? 0 == 0,
      disabled == nil || disabled == sparseLayers.map({ $0 ? 1 : 0 })
    else {
      throw ModelFactoryError.invalidConfiguration("Unsupported MiniMax M3 sparse attention.")
    }
    try validateModelConfiguration()
  }

  private typealias Fields = KeyedDecodingContainer<Key>

  private static func textFields(_ decoder: Decoder) throws -> (String, Fields) {
    let root = try decoder.container(keyedBy: Key.self)
    let family = try root.decode(String.self, forKey: .modelType)
    let nested = root.contains(.text)
    let text = try nested ? root.nestedContainer(keyedBy: Key.self, forKey: .text) : root
    let architecture =
      family == "minimax_m3_vl"
      ? "MiniMaxM3SparseForConditionalGeneration" : "MiniMaxM3SparseForCausalLM"
    guard family == "minimax_m3" || (family == "minimax_m3_vl" && nested),
      try root.decodeIfPresent([String].self, forKey: .architectures) ?? [architecture] == [
        architecture
      ],
      try text.decodeIfPresent(String.self, forKey: .modelType) ?? "minimax_m3"
        == "minimax_m3",
      try text.decodeIfPresent([String].self, forKey: .architectures) ?? [
        "MiniMaxM3SparseForCausalLM"
      ] == ["MiniMaxM3SparseForCausalLM"]
    else { throw ModelFactoryError.invalidConfiguration("Select a MiniMax M3 text decoder.") }
    return (family, text)
  }

  private static func validateOptions(_ text: Fields, intermediateSize: Int) throws {
    func flag(_ key: Key, _ expected: Bool) throws -> Bool {
      try text.decodeIfPresent(Bool.self, forKey: key) ?? expected == expected
    }
    guard try flag(.gemma, true), try flag(.qkNorm, true), try flag(.tied, false),
      try flag(.gated, false), try flag(.bias, false), try flag(.correction, true),
      try text.decodeIfPresent(String.self, forKey: .normType) ?? "per_head" == "per_head",
      try text.decodeIfPresent(String.self, forKey: .activation) ?? "swigluoai"
        == "swigluoai",
      try text.decodeIfPresent(Float.self, forKey: .beta) ?? 1 == 1,
      try text.decodeIfPresent(String.self, forKey: .scoring) ?? "sigmoid" == "sigmoid",
      try text.decode(Int.self, forKey: .shared) == 1,
      try text.decode(Int.self, forKey: .sharedIntermediate) == intermediateSize
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use MiniMax M3 per-head Gemma normalization and one packed shared expert.")
    }
  }

  private static func rotarySettings(_ text: Fields, headDim: Int) throws -> (Float, Int) {
    let rotary =
      try text.contains(.rope) ? text.nestedContainer(keyedBy: Key.self, forKey: .rope) : text
    let theta =
      try rotary.decodeIfPresent(Float.self, forKey: .theta)
      ?? text.decode(Float.self, forKey: .theta)
    let factor =
      try rotary.decodeIfPresent(Double.self, forKey: .factor)
      ?? text.decodeIfPresent(Double.self, forKey: .factor)
    let defaultFactor = 0.5
    let derived = Int(exactly: (Double(headDim) * (factor ?? defaultFactor)).rounded(.down))
    let dimension = try text.decodeIfPresent(Int.self, forKey: .rotaryDim) ?? derived ?? 0
    guard try !text.contains(.ropeScaling) || text.decodeNil(forKey: .ropeScaling),
      try rotary.decodeIfPresent(String.self, forKey: .ropeType) ?? "default" == "default",
      try rotary.decodeIfPresent(String.self, forKey: .type) ?? "default" == "default",
      factor == nil || derived == dimension
    else {
      throw ModelFactoryError.invalidConfiguration("Use default MiniMax M3 rotary positions.")
    }
    return (theta, dimension)
  }

  private static func schedule(
    _ text: Fields, _ numbers: [Int]?, _ types: Key, _ zero: String, _ one: String
  ) throws
    -> [Bool]
  {
    let names = try text.decodeIfPresent([String].self, forKey: types)
    let flags = try names?.map { name -> Int in
      guard name == zero || name == one else {
        throw ModelFactoryError.invalidConfiguration(
          "Unsupported MiniMax M3 layer \(name).")
      }
      return name == one ? 1 : 0
    }
    guard let values = numbers ?? flags, flags == nil || flags == values,
      values.allSatisfy({ $0 == 0 || $0 == 1 })
    else {
      throw ModelFactoryError.invalidConfiguration("Check MiniMax M3 layer schedules.")
    }
    return values.map { $0 == 1 }
  }

  public func validateModelConfiguration() throws {
    let pairWidth = 2
    let sizes = [
      hiddenSize, hiddenLayers, vocabularySize, maxPositionEmbeddings, attentionHeads,
      kvHeads, headDim, indexHeads, indexDim, blockSize, topKBlocks, denseIntermediateSize,
      intermediateSize, numExperts, expertsPerToken,
    ]
    guard sizes.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
      hiddenLayers == sparseLayers.count, hiddenLayers == moeLayers.count,
      attentionHeads.isMultiple(of: kvHeads), attentionHeads.isMultiple(of: indexHeads),
      attentionHeads <= Int(Int32.max) / headDim, indexHeads <= Int(Int32.max) / indexDim,
      rotaryDim > 0, rotaryDim <= headDim, rotaryDim.isMultiple(of: pairWidth),
      min(rotaryDim, indexDim).isMultiple(of: pairWidth), (0...topKBlocks).contains(localBlocks),
      intermediateSize <= Int(Int32.max) / pairWidth, numExperts < Int32.max,
      expertsPerToken <= numExperts,
      [rmsNormEps, alpha, limit, routedScalingFactor, ropeTheta].allSatisfy({ value in
        value.isFinite && value > 0
      })
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Invalid MiniMax M3 dimensions or routing.")
    }
  }
}
