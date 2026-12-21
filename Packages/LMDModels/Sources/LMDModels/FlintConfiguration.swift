//
//  FlintConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon

private let rotaryPairWidth = 2

/// RecursiveSI/flint, revision 2a247be0c0aec895ccb0ac7ca92229ec6df37288.
public struct FlintConfiguration: Codable, Sendable, ModelConfigurationValidating {
  enum Attention: String, Codable, Sendable {
    case full = "full_attention"
    case sliding = "sliding_attention"
  }

  public static let dflash2Draft = "incoai/Flint-DFlash2"
  public static let dflash2Mask = "<|reserved_150019|>"

  let modelType: String
  let architectures: [String]
  public let hiddenSize: Int
  let intermediateSize: Int
  public let layerCount: Int
  let heads: Int
  let kvHeads: Int
  let headDim: Int
  let epsilon: Float
  public let vocabularySize: Int
  let bos: Int
  let eos: [Int]
  let pad: Int
  let attentionBias: Bool
  let activation: String
  let softmaxType: String
  let layerTypes: [Attention]
  let noRoPE: [Int]
  let theta: Float
  let ropeScaling: [String: JSONValue]?
  let ropeParameters: [String: JSONValue]?
  let usesWindow: Bool
  let window: Int
  public let maxPositionEmbeddings: Int
  let denseLayers: [Int]
  let expertStep: Int
  let experts: Int
  let selected: Int
  let expertWidth: Int
  let sharedWidth: Int
  let scoreFunction: String
  let normalizeScores: Bool
  let tied: Bool

  enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case architectures
    case hiddenSize = "hidden_size"
    case intermediateSize = "intermediate_size"
    case layerCount = "num_hidden_layers"
    case heads = "num_attention_heads"
    case kvHeads = "num_key_value_heads"
    case headDim = "head_dim"
    case epsilon = "rms_norm_eps"
    case vocabularySize = "vocab_size"
    case bos = "bos_token_id"
    case eos = "eos_token_id"
    case pad = "pad_token_id"
    case attentionBias = "attention_bias"
    case activation = "hidden_act"
    case softmaxType = "softmax_type"
    case layerTypes = "layer_types"
    case noRoPE = "no_rope_layer_indices"
    case theta = "rope_theta"
    case ropeScaling = "rope_scaling"
    case ropeParameters = "rope_parameters"
    case usesWindow = "use_sliding_window"
    case window = "sliding_window"
    case maxPositionEmbeddings = "max_position_embeddings"
    case denseLayers = "mlp_only_layers"
    case expertStep = "decoder_sparse_step"
    case experts = "num_experts"
    case selected = "num_experts_per_tok"
    case expertWidth = "moe_intermediate_size"
    case sharedWidth = "shared_expert_intermediate_size"
    case scoreFunction = "router_score_function"
    case normalizeScores = "norm_topk_prob"
    case tied = "tie_word_embeddings"
  }

  public func validateModelConfiguration() throws {
    guard modelType == "flint", architectures == ["FlintForCausalLM"],
      activation == "silu", !attentionBias, !tied, softmaxType == "learnable",
      scoreFunction == "sigmoid", normalizeScores, expertStep == 1
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Select Flint with learned attention sinks, normalized sigmoid routing and an untied head.")
    }
    let dimensions = [
      hiddenSize, intermediateSize, layerCount, heads, kvHeads, headDim,
      vocabularySize, window, maxPositionEmbeddings, experts, selected, expertWidth, sharedWidth,
    ]
    guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
      heads.isMultiple(of: kvHeads), headDim.isMultiple(of: rotaryPairWidth),
      heads <= Int(Int32.max) / headDim, selected <= experts,
      hiddenSize <= Int.max / experts / expertWidth / MemoryLayout<Float>.size,
      epsilon.isFinite, epsilon > 0, theta.isFinite, theta > 0
    else {
      throw ModelFactoryError.invalidConfiguration("Check Flint model dimensions and scales.")
    }
    let fullLayers = layerTypes.indices.filter { layerTypes[$0] == .full }
    guard layerTypes.count == layerCount, usesWindow, ropeScaling == nil, ropeParameters == nil,
      noRoPE.sorted() == fullLayers, Set(denseLayers).count == denseLayers.count,
      denseLayers.allSatisfy(layerTypes.indices.contains)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check Flint's dense layers and use unscaled rotary positions on sliding layers only.")
    }
    guard !eos.isEmpty, ([bos, pad] + eos).allSatisfy({ (0..<vocabularySize).contains($0) })
    else { throw ModelFactoryError.invalidConfiguration("Check Flint special token IDs.") }
  }

}
