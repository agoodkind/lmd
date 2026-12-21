//
//  KimiK3MLAAttention.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct KimiK3MLAConfiguration: Decodable {
  let hidden: Int
  let heads: Int
  let qRank: Int?
  let kvRank: Int
  let contentWidth: Int
  let positionWidth: Int
  let valueWidth: Int
  let noPE: KimiK3Flag?
  let outputGate: KimiK3Flag?

  enum CodingKeys: String, CodingKey {
    case hidden = "hidden_size"
    case heads = "num_attention_heads"
    case qRank = "q_lora_rank"
    case kvRank = "kv_lora_rank"
    case contentWidth = "qk_nope_head_dim"
    case positionWidth = "qk_rope_head_dim"
    case valueWidth = "v_head_dim"
    case noPE = "mla_use_nope"
    case outputGate = "mla_use_output_gate"
  }

  func validateGeometry() throws {
    let (query, queryOverflow) = contentWidth.addingReportingOverflow(positionWidth)
    let (_, latentOverflow) = kvRank.addingReportingOverflow(positionWidth)
    let (source, sourceOverflow) = contentWidth.addingReportingOverflow(valueWidth)
    guard noPE != .disabled, hidden > 0, heads > 0, contentWidth > 0, positionWidth >= 0,
      valueWidth > 0, kvRank > 0, (qRank ?? 1) > 0, !queryOverflow, !latentOverflow,
      !sourceOverflow, query <= Int.max / heads, source <= Int.max / heads
    else { throw KimiK3MLAError.invalidConfiguration }
  }
}

// MARK: - KimiK3MLAError

enum KimiK3MLAError: LocalizedError {
  case invalidConfiguration
  case invalidWeight(String)

  var errorDescription: String? {
    switch self {
    case .invalidConfiguration: "Kimi K3 latent attention requires valid NoPE dimensions."
    case .invalidWeight(let name): "Kimi K3 latent attention has an incompatible tensor \(name)."
    }
  }
}

// MARK: - KimiK3MLAAttention

/// The cache stores compressed latent rows and their unrotated positional keys.
final class KimiK3MLAAttention: Module {
  let config: KimiK3MLAConfiguration
  let queryWidth: Int
  let scale: Float

  @ModuleInfo(key: "q_proj") var query: Linear?
  @ModuleInfo(key: "q_a_proj") var queryA: Linear?
  @ModuleInfo(key: "q_a_layernorm") var queryNorm: RMSNorm?
  @ModuleInfo(key: "q_b_proj") var queryB: Linear?
  @ModuleInfo(key: "kv_a_proj_with_mqa") var latent: Linear
  @ModuleInfo(key: "kv_a_layernorm") var latentNorm: RMSNorm
  @ModuleInfo(key: "embed_q") var embedQuery: Module
  @ModuleInfo(key: "unembed_out") var unembedOutput: Module
  @ModuleInfo(key: "g_proj") var gate: Linear?
  @ModuleInfo(key: "o_proj") var output: Linear
  @ModuleInfo var indexer: KimiK31Indexer?

  init(
    _ config: KimiK3MLAConfiguration,
    indexer: KimiK31IndexerConfiguration? = nil,
    epsilon: Float = 1e-5
  ) throws {
    try config.validateGeometry()
    queryWidth = config.contentWidth + config.positionWidth
    let latentWidth = config.kvRank + config.positionWidth
    self.config = config

    self.scale = 1 / sqrt(Float(queryWidth))
    let projectionWidth = config.heads * queryWidth
    let outputWidth = config.heads * config.valueWidth
    if let rank = config.qRank {
      _queryA.wrappedValue = Linear(config.hidden, rank, bias: false)
      _queryNorm.wrappedValue = RMSNorm(dimensions: rank, eps: KimiK3Dimensions.projectionEpsilon)
      _queryB.wrappedValue = Linear(rank, projectionWidth, bias: false)
    } else {
      _query.wrappedValue = Linear(config.hidden, projectionWidth, bias: false)
    }
    _latent.wrappedValue = Linear(config.hidden, latentWidth, bias: false)
    _latentNorm.wrappedValue = RMSNorm(
      dimensions: config.kvRank, eps: KimiK3Dimensions.projectionEpsilon)
    _embedQuery.wrappedValue = HeadProjection(
      inputDims: config.contentWidth, outputDims: config.kvRank, numHeads: config.heads)
    _unembedOutput.wrappedValue = HeadProjection(
      inputDims: config.kvRank, outputDims: config.valueWidth, numHeads: config.heads)
    if config.outputGate == .enabled {
      _gate.wrappedValue = Linear(config.hidden, outputWidth, bias: false)
    }
    if let indexer {
      try indexer.validate(queryRank: config.qRank)
      guard let rank = config.qRank else { throw KimiK3MLAError.invalidConfiguration }
      _indexer.wrappedValue = KimiK31Indexer(
        indexer, hidden: config.hidden, queryRank: rank, epsilon: epsilon)
    }
    _output.wrappedValue = Linear(outputWidth, config.hidden, bias: false)
    super.init()
  }

  func makeCache() -> any KVCache {
    if indexer != nil { return CacheList(KVCacheSimple(), KVCacheSimple()) }
    return KVCacheSimple()
  }

  private func project(_ module: Module, _ input: MLXArray, transpose: Bool = true) -> MLXArray {
    let projection = requiredKimiLayer(module as? any HeadProjecting)
    return projection(input, transpose: transpose)
  }

  func callAsFunction(_ x: MLXArray, cache: (any KVCache)? = nil) -> MLXArray {
    let batch = x.dim(0)
    let count = x.dim(1)
    let queryStates: MLXArray?
    let queryRows: MLXArray
    if let queryA, let queryB, let queryNorm {
      let states = queryNorm(queryA(x))
      queryStates = states
      queryRows = queryB(states)
    } else {
      queryStates = nil
      queryRows = requiredKimiLayer(query)(x)
    }

    let queries = queryRows.reshaped(batch, count, config.heads, queryWidth)
      .transposed(0, KimiK3Dimensions.sequenceAxis, 1, KimiK3Dimensions.channelAxis)
    let contentQueries = queries[.ellipsis, 0..<config.contentWidth]
    let positionQueries = queries[.ellipsis, config.contentWidth..<queryWidth]
    let rows = latent(x)
    let latentRows = expandedDimensions(latentNorm(rows[.ellipsis, 0..<config.kvRank]), axis: 1)
    let position = config.kvRank..<(config.kvRank + config.positionWidth)
    let positionRows = expandedDimensions(rows[.ellipsis, position], axis: 1)

    let history = cachedRows(
      x, queries: queryStates, latents: latentRows, positions: positionRows, cache: cache)
    let latents = history.keys
    let positions = history.positions
    let visible = history.visible
    let positionScores: MLXArray
    if config.positionWidth > 0 {
      positionScores = (positionQueries * scale).matmul(
        positions.swappedAxes(-1, KimiK3Dimensions.penultimateAxis))
    } else {
      positionScores = MLXArray.zeros(
        [count, latents.dim(KimiK3Dimensions.sequenceAxis)], dtype: x.dtype)
    }
    let scores =
      visible.map { mask in
        MLX.where(mask, positionScores, -positionScores.dtype.greatestFiniteMagnitudeArray)
      } ?? positionScores

    let attended: MLXArray
    if count == 1 {
      let projectedQueries = project(embedQuery, contentQueries)
      let latentOutput = MLXFast.scaledDotProductAttention(
        queries: projectedQueries, keys: latents, values: latents, scale: scale, mask: scores)
      attended = project(unembedOutput, latentOutput)
    } else {
      let keys = project(embedQuery, latents, transpose: false)
      let values = project(unembedOutput, latents)
      attended = MLXFast.scaledDotProductAttention(
        queries: contentQueries, keys: keys, values: values, scale: scale, mask: scores)
    }
    let transposed = attended.transposed(
      0, KimiK3Dimensions.sequenceAxis, 1, KimiK3Dimensions.channelAxis
    )
    let result = transposed.reshaped(batch, count, -1)
    return output(gate.map { result * sigmoid($0(x)) } ?? result)
  }

  private struct History {
    let keys: MLXArray
    let positions: MLXArray
    let visible: MLXArray?
  }
  private func cachedRows(
    _ x: MLXArray,
    queries: MLXArray?,
    latents: MLXArray,
    positions: MLXArray,
    cache: (any KVCache)?
  ) -> History {
    let composite = cache as? CacheList
    if indexer == nil {
      precondition(
        cache == nil || cache is KVCacheSimple, "Kimi K3 requires native latent history.")
    } else {
      precondition(cache == nil || composite != nil, "Kimi K3.1 requires index and latent history.")
    }
    let latentCache = composite?[0] ?? cache
    let indexCache = composite?[1]
    let causal = createAttentionMask(h: x, cache: latentCache, returnArray: true).mask
    let (keys, positionKeys) =
      latentCache?.update(keys: latents, values: positions)
      ?? (latents, positions)
    guard let indexer, let queries else {
      return History(keys: keys, positions: positionKeys, visible: causal)
    }
    let selected = indexer(x, queryStates: queries, mask: causal, cache: indexCache)
    if let composite {
      precondition(
        composite[0].offset == composite[1].offset, "Kimi K3.1 history must advance together.")
      composite.offset = composite[0].offset
    }
    guard let selected else { return History(keys: keys, positions: positionKeys, visible: causal) }
    if x.dim(1) == 1 {
      let rows = expandedDimensions(
        squeezed(selected, axis: KimiK3Dimensions.sequenceAxis), axis: -1)
      let selectedKeys = gatherRows(keys, rows: rows)
      let selectedPositions = gatherRows(positionKeys, rows: rows)
      return History(
        keys: selectedKeys,
        positions: selectedPositions,
        visible: causal.map { takeAlong($0, selected, axis: -1) })
    }
    var shape = selected.shape
    shape[shape.count - 1] = keys.dim(KimiK3Dimensions.sequenceAxis)
    let visible = putAlong(
      MLXArray.zeros(shape, dtype: .bool), selected, values: MLXArray(true), axis: -1)
    return History(
      keys: keys, positions: positionKeys, visible: causal.map { $0 & visible } ?? visible)
  }

  private func gatherRows(_ source: MLXArray, rows: MLXArray) -> MLXArray {
    var shape = rows.shape
    shape[shape.count - 1] = source.dim(-1)
    return takeAlong(source, broadcast(rows, to: shape), axis: KimiK3Dimensions.sequenceAxis)
  }
}
