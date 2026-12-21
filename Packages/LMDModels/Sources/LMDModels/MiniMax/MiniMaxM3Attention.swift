//
//  MiniMaxM3Attention.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MiniMax M3 applies Gemma's unit offset to the normalization weight in FP32.
final class MiniMaxM3Norm: Module, UnaryLayer {
  let weight: MLXArray
  let epsilon: Float

  init(_ width: Int, _ epsilon: Float) {
    self.weight = MLXArray.zeros([width])
    self.epsilon = epsilon
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    MLXFast.rmsNorm(x, weight: weight.asType(.float32) + 1, eps: epsilon).asType(x.dtype)
  }
}

private let sequenceAxis = 2
private let featureAxis = 3

// MARK: - MiniMaxM3Attention

final class MiniMaxM3Attention: Module {
  private let config: MiniMaxM3Configuration
  private let rope: RoPE
  private let indexRope: RoPE
  @ModuleInfo(key: "q_proj") var query: Linear
  @ModuleInfo(key: "k_proj") var key: Linear
  @ModuleInfo(key: "v_proj") var value: Linear
  @ModuleInfo(key: "o_proj") var output: Linear
  @ModuleInfo(key: "q_norm") var queryNorm: MiniMaxM3Norm
  @ModuleInfo(key: "k_norm") var keyNorm: MiniMaxM3Norm
  @ModuleInfo(key: "index_q_proj") var indexQuery: Linear?
  @ModuleInfo(key: "index_k_proj") var indexKey: Linear?
  @ModuleInfo(key: "index_q_norm") var indexQueryNorm: MiniMaxM3Norm?
  @ModuleInfo(key: "index_k_norm") var indexKeyNorm: MiniMaxM3Norm?

  init(_ config: MiniMaxM3Configuration, layer: Int) {
    self.config = config
    let width = config.hiddenSize
    let queryWidth = config.attentionHeads * config.headDim
    let kv = config.kvHeads * config.headDim
    _query.wrappedValue = Linear(width, queryWidth, bias: false)
    _key.wrappedValue = Linear(width, kv, bias: false)
    _value.wrappedValue = Linear(width, kv, bias: false)
    _output.wrappedValue = Linear(queryWidth, width, bias: false)
    _queryNorm.wrappedValue = MiniMaxM3Norm(config.headDim, config.rmsNormEps)
    _keyNorm.wrappedValue = MiniMaxM3Norm(config.headDim, config.rmsNormEps)
    rope = RoPE(dimensions: config.rotaryDim, traditional: false, base: config.ropeTheta)
    indexRope = RoPE(
      dimensions: min(config.rotaryDim, config.indexDim),
      traditional: false,
      base: config.ropeTheta)
    if config.sparseLayers[layer] {
      _indexQuery.wrappedValue = Linear(
        width, config.indexHeads * config.indexDim, bias: false)
      _indexKey.wrappedValue = Linear(width, config.indexDim, bias: false)
      _indexQueryNorm.wrappedValue = MiniMaxM3Norm(config.indexDim, config.rmsNormEps)
      _indexKeyNorm.wrappedValue = MiniMaxM3Norm(config.indexDim, config.rmsNormEps)
    }
  }

  /// Each index head chooses its own key blocks. Query positions refer to cache slots.
  static func blockMask(
    queries: MLXArray, keys: MLXArray, config: MiniMaxM3Configuration
  ) -> MLXArray {
    let batch = queries.dim(0)
    let length = queries.dim(sequenceAxis)
    let total = keys.dim(sequenceAxis)
    let width = config.blockSize
    let blocks = (total + width - 1) / width
    let positions = MLXArray((total - length)..<total).reshaped(1, 1, length, 1)
    let columns = MLXArray(0..<total)
    let visible = columns .<= positions
    if blocks <= config.topKBlocks { return visible }

    let scores = queries.asType(.float32).matmul(
      keys.asType(.float32).swappedAxes(-1, sequenceAxis))
    // A future token cannot affect the maximum of a partially visible block.
    let masked = MLX.where(visible, scores, -Float.infinity)
    let paddedLength = blocks * width
    let complete: MLXArray
    if total == paddedLength {
      complete = masked
    } else {
      let padding = MLXArray.full(
        [batch, config.indexHeads, length, paddedLength - total],
        values: MLXArray(-Float.infinity))
      complete = concatenated([masked, padding], axis: -1)
    }
    let maxima = complete.reshaped(batch, config.indexHeads, length, blocks, width).max(
      axis: -1)
    let current = floorDivide(positions, width)
    let ids = MLXArray(0..<blocks)
    let local = logicalAnd(ids .<= current, ids .> (current - config.localBlocks))
    let ranked = MLX.where(local, Float.infinity, maxima)
    // Stable sorting gives equal scores the same block order across prefill boundaries.
    let winners = argSort(-ranked, axis: -1)[.ellipsis, ..<config.topKBlocks]
    let keep = putAlong(
      MLXArray.zeros([batch, config.indexHeads, length, blocks], dtype: .bool),
      winners,
      values: MLXArray(true),
      axis: -1)
    let selected = take(keep, floorDivide(columns, width), axis: -1)
    let allowed = logicalAnd(selected, visible)
    return broadcast(
      allowed.expandedDimensions(axis: sequenceAxis),
      to: [
        batch, config.indexHeads, config.attentionHeads / config.indexHeads, length, total,
      ]
    ).reshaped(batch, config.attentionHeads, length, total)
  }

  func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
    let batch = x.dim(0)
    let length = x.dim(1)
    let pair = cache as? CacheList
    let history = pair?[0] ?? cache
    let offset = history?.offset ?? 0
    let mask = createAttentionMask(h: x, cache: history)
    let half: Float = 0.5
    let scale = pow(Float(config.headDim), -half)
    func heads(_ linear: Linear, _ count: Int) -> MLXArray {
      linear(x).reshaped(batch, length, count, -1).transposed(0, sequenceAxis, 1, featureAxis)
    }
    let queries = rope(queryNorm(heads(query, config.attentionHeads)), offset: offset)
    var keys = rope(keyNorm(heads(key, config.kvHeads)), offset: offset)
    var values = heads(value, config.kvHeads)
    var index: MLXArray?
    if let indexKey, let indexKeyNorm {
      let indexKeys = indexRope(indexKeyNorm(heads(indexKey, 1)), offset: offset)
      if let pair {
        let empty = MLXArray.zeros([batch, 1, length, 0], dtype: indexKeys.dtype)
        let (all, unused) = pair[1].update(keys: indexKeys, values: empty)
        // Even short prompts must commit the index for subsequent sparse decode.
        keys = MLX.depends(input: keys, dependencies: [all, unused])
        index = all
      } else {
        index = indexKeys
      }
    }
    if let history {
      (keys, values) = history.update(keys: keys, values: values)
      pair?.offset = history.offset
    }

    let result: MLXArray
    let total = keys.dim(sequenceAxis)
    if let index, let indexQuery, let indexQueryNorm,
      (total - 1) / config.blockSize >= config.topKBlocks
    {
      let queryIndex = indexRope(
        indexQueryNorm(heads(indexQuery, config.indexHeads)), offset: offset)
      result = sparseAttention(
        queries: queries, keys: keys, values: values, index: index, queryIndex: queryIndex)
    } else {
      result = MLXFast.scaledDotProductAttention(
        queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }
    return output(result.transposed(0, sequenceAxis, 1, featureAxis).reshaped(batch, length, -1))
  }

  private func sparseAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, index: MLXArray, queryIndex: MLXArray
  ) -> MLXArray {
    let batch = queries.dim(0)
    let length = queries.dim(sequenceAxis)
    let total = keys.dim(sequenceAxis)
    let offset = total - length
    let half: Float = 0.5
    let scale = pow(Float(config.headDim), -half)
    let maximumTile = 64
    let tile = max(1, min(maximumTile, Int(Int32.max) / total / config.attentionHeads / batch))
    var pieces = [MLXArray]()
    for start in stride(from: 0, to: length, by: tile) {
      let end = min(start + tile, length)
      let rows = start..<end
      let visible = offset + end
      var tileQuery = queryIndex[0..., 0..., rows, 0...]
      if let previous = pieces.last {
        tileQuery = MLX.depends(input: tileQuery, dependencies: [previous])
      }
      let sparse = Self.blockMask(
        queries: tileQuery, keys: index[0..., 0..., ..<visible, 0...], config: config)
      pieces.append(
        MLXFast.scaledDotProductAttention(
          queries: queries[0..., 0..., rows, 0...],
          keys: keys[0..., 0..., ..<visible, 0...],
          values: values[0..., 0..., ..<visible, 0...],
          scale: scale,
          mask: .array(sparse)))
    }
    return pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: sequenceAxis)
  }
}
