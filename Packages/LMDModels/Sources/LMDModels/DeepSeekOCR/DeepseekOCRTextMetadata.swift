//
//  DeepseekOCRTextMetadata.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

/// Use the DeepSeek V2 default when a checkpoint omits a field.
struct DeepseekOCRTextMetadata: Decodable, Sendable {
  private enum Default {
    static let vocabulary = 102_400
    static let heads = 32
    static let context = 2_048
    static let rotaryHead = 64
    static let head = 128
    static let epsilon: Float = 1e-6
    static let theta: Float = 10_000
  }

  let vocabSize: Int
  let hiddenSize: Int
  let intermediateSize: Int
  let moeIntermediateSize: Int
  let numHiddenLayers: Int
  let numAttentionHeads: Int
  let numKeyValueHeads: Int
  let nSharedExperts: Int?
  let nRoutedExperts: Int?
  let routedScalingFactor: Float
  let qLoraRank: Int?
  let qkRopeHeadDim: Int
  let vHeadDim: Int
  let qkNopeHeadDim: Int
  let topkMethod: String
  let numExpertsPerTok: Int?
  let moeLayerFreq: Int
  let firstKDenseReplace: Int
  let maxPositionEmbeddings: Int
  let rmsNormEps: Float
  let ropeTheta: Float
  let ropeScaling: [String: StringOrNumber]?
  let attentionBias: Bool

  private enum CodingKeys: String, CodingKey {
    case vocabSize = "vocab_size"
    case hiddenSize = "hidden_size"
    case intermediateSize = "intermediate_size"
    case moeIntermediateSize = "moe_intermediate_size"
    case numHiddenLayers = "num_hidden_layers"
    case numAttentionHeads = "num_attention_heads"
    case numKeyValueHeads = "num_key_value_heads"
    case nSharedExperts = "n_shared_experts"
    case nRoutedExperts = "n_routed_experts"
    case routedScalingFactor = "routed_scaling_factor"
    case qLoraRank = "q_lora_rank"
    case qkRopeHeadDim = "qk_rope_head_dim"
    case vHeadDim = "v_head_dim"
    case qkNopeHeadDim = "qk_nope_head_dim"
    case topkMethod = "topk_method"
    case numExpertsPerTok = "num_experts_per_tok"
    case moeLayerFreq = "moe_layer_freq"
    case firstKDenseReplace = "first_k_dense_replace"
    case maxPositionEmbeddings = "max_position_embeddings"
    case rmsNormEps = "rms_norm_eps"
    case ropeTheta = "rope_theta"
    case ropeScaling = "rope_scaling"
    case attentionBias = "attention_bias"
  }

  init(from decoder: any Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    func value<Value: Decodable>(_ key: CodingKeys, default fallback: Value) throws -> Value {
      try fields.decodeIfPresent(Value.self, forKey: key) ?? fallback
    }
    hiddenSize = try fields.decode(Int.self, forKey: .hiddenSize)
    intermediateSize = try fields.decode(Int.self, forKey: .intermediateSize)
    moeIntermediateSize = try fields.decode(Int.self, forKey: .moeIntermediateSize)
    numHiddenLayers = try fields.decode(Int.self, forKey: .numHiddenLayers)
    nSharedExperts = try fields.decodeIfPresent(Int.self, forKey: .nSharedExperts)
    nRoutedExperts = try fields.decodeIfPresent(Int.self, forKey: .nRoutedExperts)
    qLoraRank = try fields.decodeIfPresent(Int.self, forKey: .qLoraRank)
    numExpertsPerTok = try fields.decodeIfPresent(Int.self, forKey: .numExpertsPerTok)
    ropeScaling = try fields.decodeIfPresent(
      [String: StringOrNumber].self, forKey: .ropeScaling)
    vocabSize = try value(.vocabSize, default: Default.vocabulary)
    numAttentionHeads = try value(.numAttentionHeads, default: Default.heads)
    numKeyValueHeads = try value(.numKeyValueHeads, default: Default.heads)
    routedScalingFactor = try value(.routedScalingFactor, default: 1)
    qkRopeHeadDim = try value(.qkRopeHeadDim, default: Default.rotaryHead)
    vHeadDim = try value(.vHeadDim, default: Default.head)
    qkNopeHeadDim = try value(.qkNopeHeadDim, default: Default.head)
    topkMethod = try value(.topkMethod, default: "greedy")
    moeLayerFreq = try value(.moeLayerFreq, default: 1)
    firstKDenseReplace = try value(.firstKDenseReplace, default: 0)
    maxPositionEmbeddings = try value(.maxPositionEmbeddings, default: Default.context)
    rmsNormEps = try value(.rmsNormEps, default: Default.epsilon)
    ropeTheta = try value(.ropeTheta, default: Default.theta)
    attentionBias = try value(.attentionBias, default: false)
  }
}
