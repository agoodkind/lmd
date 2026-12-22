//
//  DeepseekV41Configuration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDWeights
import MLXLLM
import MLXLMCommon

public struct DeepseekV41Configuration: Decodable, Sendable, ModelConfigurationValidating {
  struct Rope: Decodable, Sendable {
    let type: String?
    let ropeType: String?
    let betaFast: Float
    let betaSlow: Float
    let factor: Float
    let original: Int

    enum CodingKeys: String, CodingKey {
      case type, factor
      case ropeType = "rope_type"
      case betaFast = "beta_fast"
      case betaSlow = "beta_slow"
      case original = "original_max_position_embeddings"
    }
  }

  public struct Text: Decodable, DeepseekV4Layout {
    public let modelType: String
    public let hiddenSize: Int
    public let layers: Int
    public let vocabulary: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let rotaryDim: Int
    public let queryRank: Int
    public let outputRank: Int
    public let groups: Int
    public let window: Int
    public let ratios: [Int]
    public let ropeTheta: Float
    public let compressedTheta: Float
    public let indexHeads: Int
    public let indexDim: Int
    public let indexTopK: Int
    public let maxPositionEmbeddings: Int
    public let streams: Int
    public let iterations: Int
    public let hcEpsilon: Float
    public let epsilon: Float
    public let hiddenAct: String
    public let limit: Float
    public let intermediate: Int
    public let experts: Int
    public let shared: Int
    public let topK: Int
    public let scoring: String
    public let method: String
    public let normalize: Bool
    public let routeScale: Float
    public let attentionBias: Bool
    public let tied: Bool
    public let nextLayers: Int?
    public let kvSources: [Int]
    public let indexSources: [Int]
    public let candidateSource: Int
    public let blockSize: Int
    public let blockCount: Int
    public let engramLayers: [Int]
    public let engramRows: [Int]
    public let ngramSize: Int
    public let engramVocab: Int
    public let engramHeads: Int
    public let engramDim: Int
    public let padID: Int
    public let compressedVocab: Int
    public let temperature: Float?
    let rope: Rope?
    public var hashLayers: Int { 0 }
    public var gateTemperature: Float? { temperature ?? 1 }

    public var yarn: DeepseekV4Configuration.Scaling {
      let defaultBeta: Float = 32
      return .init(
        type: rope?.ropeType ?? rope?.type ?? "yarn",
        betaFast: rope?.betaFast ?? defaultBeta,
        betaSlow: rope?.betaSlow ?? 1,
        factor: rope?.factor ?? 1,
        original: rope?.original ?? maxPositionEmbeddings)
    }

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case hiddenSize = "hidden_size"
      case layers = "num_hidden_layers"
      case vocabulary = "vocab_size"
      case heads = "num_attention_heads"
      case kvHeads = "num_key_value_heads"
      case headDim = "head_dim"
      case rotaryDim = "qk_rope_head_dim"
      case queryRank = "q_lora_rank"
      case outputRank = "o_lora_rank"
      case groups = "o_groups"
      case window = "sliding_window"
      case ratios = "compress_ratios"
      case ropeTheta = "rope_theta"
      case compressedTheta = "compress_rope_theta"
      case indexHeads = "index_n_heads"
      case indexDim = "index_head_dim"
      case indexTopK = "index_topk"
      case maxPositionEmbeddings = "max_position_embeddings"
      case streams = "hc_mult"
      case iterations = "hc_sinkhorn_iters"
      case hcEpsilon = "hc_eps"
      case epsilon = "rms_norm_eps"
      case hiddenAct = "hidden_act"
      case limit = "swiglu_limit"
      case intermediate = "moe_intermediate_size"
      case experts = "n_routed_experts"
      case shared = "n_shared_experts"
      case topK = "num_experts_per_tok"
      case scoring = "scoring_func"
      case method = "topk_method"
      case normalize = "norm_topk_prob"
      case routeScale = "routed_scaling_factor"
      case attentionBias = "attention_bias"
      case tied = "tie_word_embeddings"
      case nextLayers = "num_nextn_predict_layers"
      case kvSources = "kv_source_layer_ids"
      case indexSources = "index_source_layer_ids"
      case candidateSource = "candidate_source_layer_id"
      case blockSize = "candidate_block_size"
      case blockCount = "candidate_topk_blocks"
      case engramLayers = "engram_layer_ids"
      case engramRows = "engram_num_embeddings"
      case ngramSize = "engram_max_ngram_size"
      case engramVocab = "engram_vocab_size"
      case engramHeads = "engram_n_heads"
      case engramDim = "engram_head_dim"
      case padID = "engram_pad_token_id"
      case compressedVocab = "engram_compressed_vocab_size"
      case temperature = "gate_temp"
      case rope = "rope_scaling"
    }
  }

  public let text: Text
  public var maxPositionEmbeddings: Int { text.maxPositionEmbeddings }

  private enum CodingKeys: String, CodingKey {
    case text = "text_config"
    case family = "model_type"
    case architectures
    case converted = "omlx_deepseek_v41"
    case quantization = "quantization_config"
  }

  public init(from decoder: Decoder) throws {
    let root = try decoder.container(keyedBy: CodingKeys.self)
    let family = try root.decode(String.self, forKey: .family)
    let architectures = try root.decodeIfPresent([String].self, forKey: .architectures)
    let spec = try root.decodeIfPresent(
      DeepseekV4Configuration.Quantization.self, forKey: .quantization)
    guard ["deepseek_v41", "deepseek_v41_text"].contains(family),
      architectures == nil || architectures == ["DeepseekV41ForCausalLM"],
      !root.contains(.converted), spec?.method == nil
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Select converted DeepSeek V4.1 Flash text or affine weights.")
    }
    if root.contains(.text) {
      text = try root.decode(Text.self, forKey: .text)
      guard family == "deepseek_v41", text.modelType == "deepseek_v41_text" else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the DeepSeek V4.1 text model type.")
      }
    } else {
      text = try Text(from: decoder)
    }
  }

  public func validateEngramTokenMap(_ data: Data) throws {
    try validateModelConfiguration()
    _ = try DeepseekV41Hash(text, tokenMap: JSONDecoder().decode([Int].self, from: data))
  }

  public func validateModelConfiguration() throws {
    let settings = text
    try settings.validateDimensions(invalid: ModelFactoryError.invalidConfiguration)
    let layerLimit = 40
    let hiddenLimit = 5_120
    let expertLimit = 384
    let streamLimit = 4
    let iterationLimit = 20
    let predictionLimit = 3
    let ratioLimit = 2
    guard (1...layerLimit).contains(settings.layers),
      (1...hiddenLimit).contains(settings.hiddenSize),
      (1...expertLimit).contains(settings.experts), (1...settings.experts).contains(settings.topK),
      settings.shared == 1, settings.scoring == "sqrtsoftplus", settings.normalize,
      settings.method == "noaux_tc",
      settings.hiddenAct == "silu", !settings.attentionBias, !settings.tied,
      (settings.temperature ?? 1) > 0,
      (1...streamLimit).contains(settings.streams),
      (1...iterationLimit).contains(settings.iterations),
      (0...predictionLimit).contains(settings.nextLayers ?? 0),
      settings.ratios.count == settings.layers
        || settings.ratios.count == settings.layers + (settings.nextLayers ?? 0),
      settings.ratios.dropFirst(settings.layers).allSatisfy({ $0 == 0 }),
      (1...Int(Int32.max)).contains(settings.blockSize),
      (1...Int(Int32.max) / settings.blockSize).contains(settings.blockCount)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the DeepSeek V4.1 layer, expert and block sizes.")
    }
    for ids in [settings.kvSources, settings.indexSources, settings.engramLayers] {
      guard Set(ids).count == ids.count, ids == ids.sorted(),
        ids.allSatisfy({ (0..<settings.layers).contains($0) })
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the order and range of the V4.1 layer IDs.")
      }
    }
    guard Set(settings.kvSources).isSubset(of: Set(settings.indexSources)),
      settings.candidateSource == -1 || settings.kvSources.contains(settings.candidateSource)
    else { throw ModelFactoryError.invalidConfiguration("Check the V4.1 index sources.") }
    var previous = 0
    for (layer, ratio) in settings.ratios.prefix(settings.layers).enumerated() {
      guard (0...ratioLimit).contains(ratio),
        ratio == previous || ratio == 0 || settings.kvSources.contains(layer),
        ratio > 0 || !settings.indexSources.contains(layer),
        settings.candidateSource < 0 || layer <= settings.candidateSource
          || !settings.kvSources.contains(layer)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "A V4.1 compression range needs its own KV and index sources.")
      }
      previous = ratio
    }
    try DeepseekV41Hash.validate(settings)
  }
}
