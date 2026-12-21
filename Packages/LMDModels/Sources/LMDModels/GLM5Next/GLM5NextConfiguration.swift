//
//  GLM5NextConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon

public struct GLM5NextConfiguration: Decodable, Sendable, ModelConfigurationValidating {
  public struct LinearConfiguration: Decodable, Sendable {
    public let heads: Int
    public let dimension: Int
    public let lowerBound: Float
    public let kernel: Int
    public let linearLayers: [Int]
    public let sparseLayers: [Int]

    enum CodingKeys: String, CodingKey {
      case heads = "num_heads"
      case dimension = "head_dim"
      case lowerBound = "gate_lower_bound"
      case kernel = "short_conv_kernel_size"
      case linearLayers = "kda_layers"
      case sparseLayers = "full_attn_layers"
    }
  }

  public struct Text: Decodable, HyperConnectionLayout {
    public let modelType: String
    public let hiddenSize: Int
    public let vocabulary: Int
    public let layers: Int
    public let layerTypes: [String]
    public let mlpTypes: [String]
    public let indexerTypes: [String]
    public let linear: LinearConfiguration
    public let maxPositionEmbeddings: Int
    public let heads: Int
    public let kvHeads: Int
    public let queryRank: Int
    public let latentRank: Int
    public let keyDim: Int
    public let queryDim: Int
    public let valueDim: Int
    public let rotaryDim: Int
    public let noPosition: Bool
    public let indexHeads: Int
    public let indexDim: Int
    public let indexTopK: Int
    public let poolSize: Int
    public let poolCompress: Bool
    public let keepTail: Bool
    public let streams: Int
    public let iterations: Int
    public let hcEpsilon: Float
    public let epsilon: Float
    public let hyper: Bool
    public let limit: Float
    public let intermediate: Int
    public let moeIntermediate: Int
    public let experts: Int
    public let shared: Int
    public let topK: Int
    public let denseLayers: Int
    public let groups: Int
    public let selectedGroups: Int
    public let scoring: String
    public let method: String
    public let normalize: Bool
    public let routeScale: Float
    public let routerType: String
    public let attentionBias: Bool
    public let tied: Bool
    public let activation: String
    public let predictLayers: Int?

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case hiddenSize = "hidden_size"
      case vocabulary = "vocab_size"
      case layers = "num_hidden_layers"
      case layerTypes = "layer_types"
      case mlpTypes = "mlp_layer_types"
      case indexerTypes = "indexer_types"
      case linear = "linear_attn_config"
      case maxPositionEmbeddings = "max_position_embeddings"
      case heads = "num_attention_heads"
      case kvHeads = "num_key_value_heads"
      case queryRank = "q_lora_rank"
      case latentRank = "kv_lora_rank"
      case keyDim = "qk_nope_head_dim"
      case queryDim = "qk_head_dim"
      case valueDim = "v_head_dim"
      case rotaryDim = "qk_rope_head_dim"
      case noPosition = "mla_use_nope"
      case indexHeads = "index_n_heads"
      case indexDim = "index_head_dim"
      case indexTopK = "index_topk"
      case poolSize = "index_kpool"
      case poolCompress = "index_kpool_compress"
      case keepTail = "index_kpool_always_select_tail"
      case streams = "hc_mult"
      case iterations = "hc_sinkhorn_iters"
      case hcEpsilon = "hc_eps"
      case epsilon = "rms_norm_eps"
      case hyper = "mhc"
      case limit = "swiglu_limit"
      case intermediate = "intermediate_size"
      case moeIntermediate = "moe_intermediate_size"
      case experts = "n_routed_experts"
      case shared = "n_shared_experts"
      case topK = "num_experts_per_tok"
      case denseLayers = "first_k_dense_replace"
      case groups = "n_group"
      case selectedGroups = "topk_group"
      case scoring = "scoring_func"
      case method = "topk_method"
      case normalize = "norm_topk_prob"
      case routeScale = "routed_scaling_factor"
      case routerType = "moe_router_dtype"
      case attentionBias = "attention_bias"
      case tied = "tie_word_embeddings"
      case activation = "hidden_act"
      case predictLayers = "num_nextn_predict_layers"
    }
  }

  public let text: Text
  public var maxPositionEmbeddings: Int { text.maxPositionEmbeddings }

  private enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case architectures
    case text = "text_config"
    case quantization = "quantization_config"
  }

  public init(from decoder: Decoder) throws {
    let root = try decoder.container(keyedBy: CodingKeys.self)
    let family = try root.decode(String.self, forKey: .modelType)
    let classes = try root.decodeIfPresent([String].self, forKey: .architectures)
    let quantization = try root.decodeIfPresent(
      DeepseekV4Configuration.Quantization.self, forKey: .quantization)
    guard quantization?.method == nil else {
      throw ModelFactoryError.invalidConfiguration(
        "Convert GLM-5.3 Flash to floating or affine MLX weights.")
    }
    if family == "glm5_next", classes == ["Glm5NextForConditionalGeneration"] {
      text = try root.decode(Text.self, forKey: .text)
    } else if family == "glm5_next_text", !root.contains(.text) {
      text = try Text(from: decoder)
    } else {
      throw ModelFactoryError.invalidConfiguration("Select a GLM-5.3 Flash checkpoint.")
    }
  }

  public func validateModelConfiguration() throws {
    let settings = text
    let maximumStreams = 4
    let maximumIterations = 20
    let maximumLayers = 45
    guard settings.modelType == "glm5_next_text", settings.activation == "silu",
      !settings.attentionBias, !settings.tied,
      settings.noPosition, settings.rotaryDim == 0, settings.queryDim == settings.keyDim,
      settings.kvHeads == settings.heads,
      settings.hyper, (1...maximumStreams).contains(settings.streams),
      (1...maximumIterations).contains(settings.iterations),
      (1...maximumLayers).contains(settings.layers), (0...1).contains(settings.predictLayers ?? 0),
      settings.layerTypes.count == settings.layers, settings.mlpTypes.count == settings.layers,
      settings.indexerTypes == Array(repeating: "full", count: settings.layers)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the GLM-5 Next text architecture and schedules.")
    }
    let linear = settings.layerTypes.indices.filter { index in
      settings.layerTypes[index] == "linear_attention"
    }
    let sparse = settings.layerTypes.indices.filter { index in
      settings.layerTypes[index] == "deepseek_sparse_attention"
    }
    guard !linear.isEmpty, !sparse.isEmpty, linear.count + sparse.count == settings.layers,
      settings.linear.linearLayers == linear, settings.linear.sparseLayers == sparse,
      (0..<settings.layers).contains(settings.denseLayers),
      settings.mlpTypes.indices.allSatisfy({ index in
        settings.mlpTypes[index] == (index < settings.denseLayers ? "dense" : "sparse")
      })
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the GLM-5 Next recurrent, sparse and dense layers.")
    }
    try validateDimensions(settings)
  }

  private func validateDimensions(_ settings: Text) throws {
    let projections = 3
    let kernel = 4
    let poolSize = 4
    let maximumExperts = 288
    let sizes = [
      settings.hiddenSize, settings.vocabulary, settings.heads, settings.keyDim, settings.valueDim,
      settings.queryRank, settings.latentRank,
      settings.indexHeads, settings.indexDim, settings.indexTopK, settings.linear.heads,
      settings.linear.dimension,
      settings.intermediate, settings.moeIntermediate, settings.maxPositionEmbeddings,
    ]
    let limit = Int(Int32.max)
    guard sizes.allSatisfy({ $0 > 0 && $0 <= limit }),
      settings.keyDim <= limit - settings.valueDim,
      settings.heads <= limit / (settings.keyDim + settings.valueDim),
      settings.linear.heads <= limit / projections / settings.linear.dimension,
      settings.linear.kernel == kernel,
      settings.linear.lowerBound.isFinite, settings.linear.lowerBound < 0,
      settings.indexHeads <= limit / settings.indexDim,
      settings.poolSize == poolSize, settings.keepTail, settings.poolCompress,
      settings.indexTopK.isMultiple(of: settings.poolSize),
      settings.indexTopK <= limit - settings.poolSize,
      settings.hiddenSize <= limit / settings.streams
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check GLM-5 Next attention and index pool dimensions.")
    }
    let factors = [settings.limit, settings.hcEpsilon, settings.epsilon, settings.routeScale]
    guard (1...maximumExperts).contains(settings.experts),
      (1...settings.experts).contains(settings.topK),
      settings.shared == 1,
      settings.normalize, settings.groups == 1, settings.selectedGroups == 1,
      settings.scoring == "sigmoid",
      settings.method == "noaux_tc", settings.routerType == "float32",
      factors.allSatisfy({ $0.isFinite && $0 > 0 })
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check GLM-5 Next routing and normalization.")
    }
  }
}
