//
//  KimiK31Indexer.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct KimiK31IndexerConfiguration: Decodable {
  let heads: Int
  let width: Int
  let topK: Int
  let layers: [Int]
  let ropeWidth: Int?
  let reuseFrequency: Int?
  let keyNorm: String?

  enum CodingKeys: String, CodingKey {
    case heads = "index_num_heads"
    case width = "index_head_dim"
    case topK = "index_topk"
    case layers = "dsa_layers"
    case ropeWidth = "index_rope_dim"
    case reuseFrequency = "index_topk_freq"
    case keyNorm = "index_k_norm_type"
  }

  func validate(queryRank: Int?) throws {
    guard let queryRank, queryRank > 0, heads > 0, width > 0, topK > 0,
      heads <= Int.max / width, (ropeWidth ?? 0) == 0, (reuseFrequency ?? 1) == 1,
      keyNorm == nil || keyNorm == "layernorm"
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Kimi K3.1 needs factored queries and unrotated LayerNorm index keys without index reuse.")
    }
  }
}

// MARK: - KimiK31Indexer

final class KimiK31Indexer: Module {
  let config: KimiK31IndexerConfiguration
  let scale: Float
  @ModuleInfo(key: "wq_b") var query: Linear
  @ModuleInfo(key: "wk") var key: Linear
  @ModuleInfo(key: "k_norm") var norm: LayerNorm
  @ModuleInfo(key: "weights_proj") var weights: Linear

  init(_ config: KimiK31IndexerConfiguration, hidden: Int, queryRank: Int, epsilon: Float) {
    self.config = config
    scale = (1 / sqrt(Float(config.heads))) * (1 / sqrt(Float(config.width)))
    _query.wrappedValue = Linear(queryRank, config.heads * config.width, bias: false)
    _key.wrappedValue = Linear(hidden, config.width, bias: false)
    _norm.wrappedValue = LayerNorm(dimensions: config.width, eps: epsilon)
    _weights.wrappedValue = Linear(hidden, config.heads, bias: false)
    super.init()
  }

  func callAsFunction(
    _ input: MLXArray, queryStates: MLXArray, mask: MLXArray?, cache: (any KVCache)?
  ) -> MLXArray? {
    let (batch, count) = (input.dim(0), input.dim(1))
    let queries = query(queryStates).reshaped(batch, count, config.heads, config.width)
      .swappedAxes(1, KimiK3Dimensions.sequenceAxis)
    let keys = norm(key(input)).reshaped(batch, 1, count, config.width)
    let unused = MLXArray.zeros([batch, 1, count, 0], dtype: keys.dtype)
    let history = cache?.update(keys: keys, values: unused).0 ?? keys
    let length = history.dim(KimiK3Dimensions.sequenceAxis)
    guard length > config.topK else { return nil }
    let activation = maximum(
      queries.matmul(history.swappedAxes(-1, KimiK3Dimensions.penultimateAxis)), 0)
    let projected = (weights(input) * scale).swappedAxes(-1, KimiK3Dimensions.penultimateAxis)
    let weighted = activation * expandedDimensions(projected, axis: -1)
    let total: MLXArray
    if count > 1 {
      var rows = weighted[0..., 0..<1, 0..., 0...]
      for head in 1..<config.heads {
        rows += weighted[0..., head..<(head + 1), 0..., 0...]
      }
      total = rows
    } else {
      total = weighted.sum(axis: 1, keepDims: true)
    }
    let scores = mask.map { MLX.where($0, total, -Float.infinity) } ?? total
    let cutoff = length - config.topK
    return stopGradient(argPartition(scores, kth: cutoff, axis: -1)[.ellipsis, cutoff..<length])
  }
}
