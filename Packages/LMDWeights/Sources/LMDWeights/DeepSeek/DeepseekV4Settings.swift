//
//  DeepseekV4Settings.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

public struct DeepseekV4Scaling: Codable, Sendable {
  public let type: String
  public let betaFast: Float
  public let betaSlow: Float
  public let factor: Float
  public let original: Int

  public init(type: String, betaFast: Float, betaSlow: Float, factor: Float, original: Int) {
    self.type = type
    self.betaFast = betaFast
    self.betaSlow = betaSlow
    self.factor = factor
    self.original = original
  }

  enum CodingKeys: String, CodingKey {
    case type, factor
    case betaFast = "beta_fast"
    case betaSlow = "beta_slow"
    case original = "original_max_position_embeddings"
  }
}

// MARK: - Geometry

private enum Geometry {
  static let layers = 61
  static let hidden = 7_168
  static let experts = 384
  static let intermediate = 3_072
  static let heads = 128
  static let headDim = 512
  static let groups = 16
  static let outputRank = 1_024
  static let queryRank = 1_536
  static let indexHeads = 64
  static let indexDim = 128
  static let indexTopK = 1_024
  static let topK = 6
  static let hashLayers = 3
  static let streams = 4
  static let sparse = 4
  static let dense = 128
  static let vocabulary = 129_280
  static let rotaryDim = 64
  static let window = 128
  static let context = 1_048_576
  static let iterations = 20
  static let routeScale: Float = 2.5
  static let flashLayers = 43
  static let flashHidden = 4_096
  static let flashExperts = 256
  static let interval = 2
  static let initialLayers = 2
}

// MARK: - DeepseekV4Settings

public struct DeepseekV4Settings<Metadata: Codable & Sendable & Equatable>: Codable, Sendable {
  public typealias Scaling = DeepseekV4Scaling
  public struct Quantization: Codable, Sendable {
    public let method: String?

    enum CodingKeys: String, CodingKey {
      case method = "quant_method"
    }
  }

  let modelType: String
  let architectures: [String]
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
  let scaling: Scaling
  public let indexHeads: Int
  public let indexDim: Int
  public let indexTopK: Int
  public let maxPositionEmbeddings: Int
  public let streams: Int
  public let iterations: Int
  public let hcEpsilon: Float
  public let epsilon: Float
  let hiddenAct: String
  public let limit: Float
  public let intermediate: Int
  public let experts: Int
  public let shared: Int
  public let topK: Int
  public let hashLayers: Int
  let scoring: String
  let method: String
  let normalize: Bool
  public let routeScale: Float
  let attentionBias: Bool
  let tied: Bool
  let nextLayers: Int?
  let visionLayers: Int?
  let visionConfig: Metadata?
  let draftBlock: Int?
  private let quantization: [String: Metadata]?
  private let quantizationConfig: [String: Metadata]?

  enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case architectures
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
    case scaling = "rope_scaling"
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
    case hashLayers = "num_hash_layers"
    case scoring = "scoring_func"
    case method = "topk_method"
    case normalize = "norm_topk_prob"
    case routeScale = "routed_scaling_factor"
    case attentionBias = "attention_bias"
    case tied = "tie_word_embeddings"
    case nextLayers = "num_nextn_predict_layers"
    case visionLayers = "vision_n_layers"
    case visionConfig = "vision_config"
    case draftBlock = "dspark_block_size"
    case quantization
    case quantizationConfig = "quantization_config"
  }

  public func validate(null: Metadata, invalid: (String) -> any Error) throws {
    let quantMethod = quantizationConfig?["quant_method"]
    guard modelType == "deepseek_v4", architectures == ["DeepseekV4ForCausalLM"],
      visionLayers == nil, visionConfig == nil, draftBlock == nil,
      quantMethod == nil || quantMethod == null,
      !attentionBias, !tied, hiddenAct == "silu",
      (1...Geometry.layers).contains(layers), (1...Geometry.hidden).contains(hiddenSize),
      (1...Geometry.experts).contains(experts), (1...experts).contains(topK), shared == 1,
      (0...layers).contains(hashLayers), scoring == "sqrtsoftplus",
      method == "noaux_tc", normalize
    else {
      throw invalid(
        "Select converted DeepSeek V4 text weights with stacked experts.")
    }
    // Converted checkpoints may append one unused prediction layer.
    guard (0...1).contains(nextLayers ?? 0),
      ratios.count == layers || ratios.count == layers + (nextLayers ?? 0),
      validSchedule,
      ratios.count == layers || ratios.last == 0,
      (1...Geometry.streams).contains(streams), (1...Geometry.iterations).contains(iterations)
    else {
      throw invalid(
        "Check the DeepSeek V4 compression and stream schedule.")
    }
    try validateDimensions(invalid: invalid)
  }

  private var proGeometry: Bool {
    layers == Geometry.layers && hiddenSize == Geometry.hidden && experts == Geometry.experts
      && intermediate == Geometry.intermediate
      && heads == Geometry.heads && headDim == Geometry.headDim && groups == Geometry.groups
      && outputRank == Geometry.outputRank
      && queryRank == Geometry.queryRank && indexHeads == Geometry.indexHeads
      && indexDim == Geometry.indexDim && indexTopK == Geometry.indexTopK
      && topK == Geometry.topK && hashLayers == Geometry.hashLayers && streams == Geometry.streams
      && ratios.first == Geometry.dense
  }

  // The original mlx-community/DeepSeek-V4-Pro declares only the affine default.
  public func hasLegacyProMetadata(affine: [String: Metadata]) -> Bool {
    proGeometry && validSchedule && vocabulary == Geometry.vocabulary
      && rotaryDim == Geometry.rotaryDim
      && window == Geometry.window && maxPositionEmbeddings == Geometry.context
      && iterations == Geometry.iterations
      && nextLayers == 1 && ratios.count == layers + 1 && ratios.last == 0
      && routeScale == Geometry.routeScale && quantization == affine && quantizationConfig == affine
  }

  private var validSchedule: Bool {
    if layers > Geometry.flashLayers || hiddenSize > Geometry.flashHidden
      || experts > Geometry.flashExperts, !proGeometry
    {
      return false
    }
    if ratios.first == 0 {
      return ratios.allSatisfy { [0, Geometry.sparse, Geometry.dense].contains($0) }
    }
    // Pro compresses both initial layers and indexes every other layer after them.
    guard layers > Geometry.initialLayers else { return false }
    return ratios.prefix(layers).enumerated().allSatisfy { index, ratio in
      ratio
        == (index >= Geometry.initialLayers && index.isMultiple(of: Geometry.interval)
          ? Geometry.sparse : Geometry.dense)
    }
  }
}

// MARK: - HyperConnectionLayout

public protocol HyperConnectionLayout: Sendable {
  var hiddenSize: Int { get }
  var streams: Int { get }
  var iterations: Int { get }
  var hcEpsilon: Float { get }
  var epsilon: Float { get }
}

// MARK: - DeepseekV4Layout

public protocol DeepseekV4Layout: HyperConnectionLayout {
  var vocabulary: Int { get }
  var heads: Int { get }
  var kvHeads: Int { get }
  var headDim: Int { get }
  var rotaryDim: Int { get }
  var queryRank: Int { get }
  var outputRank: Int { get }
  var groups: Int { get }
  var window: Int { get }
  var ratios: [Int] { get }
  var ropeTheta: Float { get }
  var compressedTheta: Float { get }
  var indexHeads: Int { get }
  var indexDim: Int { get }
  var indexTopK: Int { get }
  var maxPositionEmbeddings: Int { get }
  var limit: Float { get }
  var intermediate: Int { get }
  var experts: Int { get }
  var topK: Int { get }
  var hashLayers: Int { get }
  var routeScale: Float { get }
  var yarn: DeepseekV4Scaling { get }
  var gateTemperature: Float? { get }
}

// MARK: - DeepseekV4Settings

extension DeepseekV4Settings: DeepseekV4Layout {
  public var yarn: Scaling { scaling }
  public var gateTemperature: Float? { nil }
}

// MARK: - DeepseekV4Layout

extension DeepseekV4Layout {
  public func validateDimensions(invalid: (String) -> any Error) throws {
    let scaling = yarn
    let pairWidth = 2
    let dimensions = [
      heads, headDim, rotaryDim, queryRank, outputRank, groups, vocabulary, intermediate,
      indexDim, indexHeads, indexTopK, window, maxPositionEmbeddings, scaling.original,
    ]
    guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }), kvHeads == 1,
      heads.isMultiple(of: groups), headDim.isMultiple(of: pairWidth),
      indexDim.isMultiple(of: pairWidth),
      rotaryDim.isMultiple(of: pairWidth), rotaryDim <= min(headDim, indexDim),
      heads <= Int(Int32.max) / headDim, groups <= Int(Int32.max) / outputRank,
      indexHeads <= Int(Int32.max) / indexDim,
      max(headDim, indexDim) <= Int(Int32.max) / pairWidth,
      window <= maxPositionEmbeddings
    else {
      throw invalid(
        "Check the DeepSeek V4 projection dimensions.")
    }
    try validateScales(invalid: invalid)
  }

  private func validateScales(invalid: (String) -> any Error) throws {
    let scaling = yarn
    let scales = [
      hcEpsilon, epsilon, limit, routeScale, ropeTheta, compressedTheta, scaling.factor,
      scaling.betaFast, scaling.betaSlow,
    ]
    guard scales.allSatisfy({ $0.isFinite && $0 > 0 }), scaling.type == "yarn",
      scaling.factor >= 1, scaling.betaFast >= scaling.betaSlow,
      compressedTheta > 1, ropeTheta > 1
    else {
      throw invalid(
        "Check the DeepSeek V4 scales and YaRN settings.")
    }
  }
}
