//
//  GLM5NextAttention.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// GLM pools index keys only. Attention still reads the individual latent rows.
final class GLM5NextSparseCache: BaseKVCache {
  var latent: MLXArray?
  var pooled: MLXArray?
  var pendingKeys: MLXArray?
  var pendingGates: MLXArray?

  override func innerState() -> [MLXArray] {
    [latent, pooled, pendingKeys, pendingGates].compactMap(\.self)
  }

  override func copy() -> any KVCache {
    let result = GLM5NextSparseCache()
    result.offset = offset
    result.latent = latent
    result.pooled = pooled
    result.pendingKeys = pendingKeys
    result.pendingGates = pendingGates
    return result
  }

  func append(_ new: MLXArray) -> MLXArray {
    let rows = latent.map { concatenated([$0, new], axis: 1) } ?? new
    latent = rows
    offset += new.dim(1)
    return rows
  }

  func pool(keys: MLXArray, gates: MLXArray, bias: MLXArray) -> MLXArray? {
    let width = bias.dim(0)
    let all = pendingKeys.map { concatenated([$0, keys], axis: 1) } ?? keys
    let scores = pendingGates.map { concatenated([$0, gates], axis: 1) } ?? gates
    let end = all.dim(1) - all.dim(1) % width
    if end < all.dim(1) {
      let tail = MLXArray(end..<all.dim(1))
      pendingKeys = take(all, tail, axis: 1)
      pendingGates = take(scores, tail, axis: 1)
    } else {
      pendingKeys = nil
      pendingGates = nil
    }
    guard end > 0 else { return pooled }
    let poolAxis = 2
    let shape = [keys.dim(0), end / width, width, keys.dim(poolAxis)]
    let logits = scores[0..., ..<end].reshaped(shape) + bias
    let weights = softmax(logits, axis: poolAxis)
    let rows = (weights * all[0..., ..<end].reshaped(shape)).sum(axis: poolAxis)
    let result = pooled.map { concatenated([$0, rows], axis: 1) } ?? rows
    pooled = result
    return result
  }
}

// MARK: - GLM5NextIndexer

final class GLM5NextIndexer: Module {
  let config: GLM5NextConfiguration.Text
  @ModuleInfo(key: "wq_b") var query: Linear
  @ModuleInfo var wk: Linear
  @ModuleInfo(key: "k_norm") var norm: LayerNorm
  @ModuleInfo(key: "weights_proj") var weights: Linear
  @ParameterInfo(key: "index_kpool_compress_ape") var positions: MLXArray
  @ParameterInfo(key: "index_kpool_compress_gate") var gate: MLXArray

  init(_ settings: GLM5NextConfiguration.Text) {
    config = settings
    _query.wrappedValue = Linear(
      settings.queryRank, settings.indexHeads * settings.indexDim, bias: false)
    _wk.wrappedValue = Linear(settings.hiddenSize, settings.indexDim, bias: false)
    let epsilon: Float = 1e-6
    _norm.wrappedValue = LayerNorm(dimensions: settings.indexDim, eps: epsilon)
    _weights.wrappedValue = Linear(settings.hiddenSize, settings.indexHeads, bias: false)
    _positions.wrappedValue = MLXArray.zeros([settings.poolSize, settings.indexDim])
    _gate.wrappedValue = MLXArray.zeros([settings.indexDim, settings.hiddenSize])
    super.init()
  }

  func select(_ scores: MLXArray, offset: Int) -> MLXArray {
    let (batch, length, pools) = scores.shape3
    let width = config.poolSize
    let end = MLXArray((offset + 1)..<(offset + 1 + length)).reshaped(length, 1)
    let complete = floorDivide(end, width)
    let visible = MLXArray(0..<pools) .< complete
    let count = min(config.indexTopK / width, pools)
    let order = argSort(MLX.where(visible, -scores, Float.infinity), axis: -1)
    let chosen = MLX.sorted(order[.ellipsis, ..<count], axis: -1).asType(.int32)
    let groups = MLX.where(chosen .< complete, chosen, -1).expandedDimensions(axis: -1)
    let expanded = groups * width + MLXArray(0..<width)
    let rows = MLX.where(expanded .>= 0, expanded, -1).reshaped(batch, length, -1)
    // Every query keeps all positions in its unfinished group, even when a later
    // query in the same chunk completes that group.
    let positionAxis = 2
    let suffix = complete * width + MLXArray(0..<(width - 1))
    let tail = MLX.where(suffix .< end, suffix, -1)
    return concatenated(
      [rows, broadcast(tail, to: [batch, length, width - 1])], axis: positionAxis)
  }

  func callAsFunction(
    _ x: MLXArray, residual: MLXArray, cache: GLM5NextSparseCache
  ) -> MLXArray? {
    let keys = norm(wk(x))
    let gates = matmul(x, gate.T)
    let pooled = cache.pool(keys: keys, gates: gates, bias: positions)
    guard let pooled, cache.offset + x.dim(1) > config.indexTopK else { return nil }
    let queryRows = query(residual).reshaped(x.dim(0), x.dim(1), config.indexHeads, config.indexDim)
    let headAxis = 2
    let matrix = pooled.swappedAxes(1, headAxis).expandedDimensions(axis: 1)
    let dot = matmul(queryRows, matrix)
    let scale = 1 / sqrt(Float(config.indexHeads * config.indexDim))
    let factors = (weights(x) * scale).asType(queryRows.dtype).expandedDimensions(axis: -1)
    return select((maximum(dot, 0) * factors).sum(axis: headAxis), offset: cache.offset)
  }
}

// MARK: - GLM5NextAttention

final class GLM5NextAttention: Module {
  let config: GLM5NextConfiguration.Text
  @ModuleInfo(key: "q_a_proj") var queryA: Linear
  @ModuleInfo(key: "q_a_layernorm") var queryNorm: RMSNorm
  @ModuleInfo(key: "q_b_proj") var queryB: Linear
  @ModuleInfo(key: "kv_a_proj_with_mqa") var latent: Linear
  @ModuleInfo(key: "kv_a_layernorm") var latentNorm: RMSNorm
  @ModuleInfo(key: "embed_q") var embedQuery: HeadProjection
  @ModuleInfo(key: "unembed_out") var unembed: HeadProjection
  @ModuleInfo(key: "o_proj") var output: Linear
  let indexer: GLM5NextIndexer

  init(_ settings: GLM5NextConfiguration.Text) {
    config = settings
    _queryA.wrappedValue = Linear(settings.hiddenSize, settings.queryRank, bias: false)
    _queryNorm.wrappedValue = RMSNorm(dimensions: settings.queryRank, eps: settings.epsilon)
    _queryB.wrappedValue = Linear(settings.queryRank, settings.heads * settings.keyDim, bias: false)
    _latent.wrappedValue = Linear(settings.hiddenSize, settings.latentRank, bias: false)
    _latentNorm.wrappedValue = RMSNorm(dimensions: settings.latentRank, eps: settings.epsilon)
    _embedQuery.wrappedValue = HeadProjection(
      inputDims: settings.keyDim, outputDims: settings.latentRank, numHeads: settings.heads)
    _unembed.wrappedValue = HeadProjection(
      inputDims: settings.latentRank, outputDims: settings.valueDim, numHeads: settings.heads)
    _output.wrappedValue = Linear(
      settings.heads * settings.valueDim, settings.hiddenSize, bias: false)
    indexer = GLM5NextIndexer(settings)
    super.init()
  }

  func attend(_ queryRows: MLXArray, rows: MLXArray, selected: MLXArray?) -> MLXArray {
    let (batch, heads, length, rank) = queryRows.shape4
    let scale = 1 / sqrt(Float(config.keyDim))
    guard let selected else {
      let kv = rows.expandedDimensions(axis: 1)
      let mask = createCausalMask(n: length, offset: rows.dim(1) - length)
      return MLXFast.scaledDotProductAttention(
        queries: queryRows, keys: kv, values: kv, scale: scale, mask: .array(mask))
    }
    let base = MLXArray(0..<batch).reshaped(batch, 1, 1) * rows.dim(1)
    let indices = maximum(selected, 0) + base
    let kv = rows.reshaped(-1, rank)[indices].reshaped(batch * length, 1, -1, rank)
    let valid = (selected .>= 0).reshaped(batch * length, 1, 1, -1)
    let headAxis = 2
    let queries = queryRows.swappedAxes(1, headAxis).reshaped(batch * length, heads, 1, rank)
    let result = MLXFast.scaledDotProductAttention(
      queries: queries, keys: kv, values: kv, scale: scale, mask: .array(valid)
    )
    return result.reshaped(batch, length, heads, rank).swappedAxes(1, headAxis)
  }

  func callAsFunction(_ x: MLXArray, cache: GLM5NextSparseCache) -> MLXArray {
    let (batch, length, _) = x.shape3
    let residual = queryNorm(queryA(x))
    let selected = indexer(x, residual: residual, cache: cache)
    let queryRows = queryB(residual).reshaped(batch, length, config.heads, config.keyDim)
    let headAxis = 2
    let queries = embedQuery(queryRows.swappedAxes(1, headAxis))
    let rows = cache.append(latentNorm(latent(x)))
    let y = attend(queries, rows: rows, selected: selected)
    return output(unembed(y).swappedAxes(1, headAxis).reshaped(batch, length, -1))
  }
}
