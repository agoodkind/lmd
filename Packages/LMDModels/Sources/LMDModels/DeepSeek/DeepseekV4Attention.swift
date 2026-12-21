//
//  DeepseekV4Attention.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

private let groupedRatio = 4
private let lanesPerPair = 2
private let headAxis = 2
private let columnAxis = -2
private let minimumSpan: Float = 0.001
private let scoreLimit = 8_388_608

// Flash rotates adjacent pairs in the last coordinates, including an inverse
// transform before the grouped output projection.
struct DeepseekV4Rotary {
  let dimensions: Int
  private let frequencies: MLXArray

  init(_ config: any DeepseekV4Layout, compressed: Bool) {
    let width = config.rotaryDim
    dimensions = width
    let base = compressed ? config.compressedTheta : config.ropeTheta
    let yarn = config.yarn
    func correction(_ rotations: Float) -> Float {
      Float(width) * log(Float(yarn.original) / (rotations * Float(lanesPerPair) * Float.pi))
        / (Float(lanesPerPair) * log(base))
    }
    let low = max(0, floor(correction(yarn.betaFast)))
    let high = min(Float(width - 1), ceil(correction(yarn.betaSlow)))
    let span = high == low ? minimumSpan : high - low
    let values = (0..<width / lanesPerPair).map { index -> Float in
      let period = pow(base, Float(lanesPerPair * index) / Float(width))
      guard compressed else { return period }
      let ramp = min(1, max(0, (Float(index) - low) / span))
      return period / (1 - ramp + ramp / yarn.factor)
    }
    frequencies = MLXArray(values)
  }

  func callAsFunction(
    _ x: MLXArray,
    offset: Int,
    step: Int = 1,
    inverse: Bool = false
  ) -> MLXArray {
    let start = x.dim(-1) - dimensions
    let tail = start == 0 ? x : x[.ellipsis, start...]
    let rotated = MLXFast.RoPE(
      tail,
      dimensions: dimensions,
      traditional: true,
      base: nil,
      scale: Float(inverse ? -step : step),
      offset: offset,
      freqs: frequencies)
    guard start > 0 else { return rotated }
    return concatenated([x[.ellipsis, ..<start], rotated], axis: -1)
  }
}

// MARK: - DeepseekV4Compressor

final class DeepseekV4Compressor: Module {
  let ratio: Int
  @ModuleInfo var wkv: Linear
  @ModuleInfo var wgate: Linear
  @ParameterInfo var ape: MLXArray
  @ModuleInfo var norm: RMSNorm

  init(_ config: DeepseekV4Configuration, ratio: Int, width: Int) {
    self.ratio = ratio
    let lanes = ratio == groupedRatio ? lanesPerPair * width : width
    _wkv.wrappedValue = Linear(config.hiddenSize, lanes, bias: false)
    _wgate.wrappedValue = Linear(config.hiddenSize, lanes, bias: false)
    _ape.wrappedValue = MLXArray.zeros([ratio, lanes])
    _norm.wrappedValue = RMSNorm(dimensions: width, eps: config.epsilon)
    super.init()
  }

  func callAsFunction(
    _ x: MLXArray,
    cache: DeepseekV4Cache,
    pool: DeepseekV4Cache.Pool,
    rotary: DeepseekV4Rotary
  ) -> MLXArray? {
    cache.append(wkv(x), gates: wgate(x), bias: ape, pool: pool) { rows, start in
      rotary(norm(rows), offset: start, step: ratio)
    }
  }
}

// MARK: - DeepseekV4Indexer

final class DeepseekV4Indexer: Module {
  let compressor: DeepseekV4Compressor
  let heads: Int
  let width: Int
  let topK: Int
  @ModuleInfo(key: "wq_b") var query: Linear
  @ModuleInfo(key: "weights_proj") var weights: Linear

  init(_ config: DeepseekV4Configuration) {
    heads = config.indexHeads
    width = config.indexDim
    topK = config.indexTopK
    compressor = DeepseekV4Compressor(config, ratio: groupedRatio, width: width)
    _query.wrappedValue = Linear(config.queryRank, heads * width, bias: false)
    _weights.wrappedValue = Linear(config.hiddenSize, heads, bias: false)
    super.init()
  }

  func select(
    _ x: MLXArray,
    residual: MLXArray,
    keys: MLXArray,
    rotation: (DeepseekV4Rotary, Int),
    visible: MLXArray
  ) -> MLXArray {
    let querySlice = query(residual).reshaped(x.dim(0), x.dim(1), heads, width)
      .swappedAxes(1, headAxis)
    let rotated = rotation.0(querySlice, offset: rotation.1).asType(.float32)
    let matrix = keys.asType(.float32).expandedDimensions(axis: 1).swappedAxes(-1, columnAxis)
    let scores = matmul(rotated, matrix)
    let factors = weights(x).asType(.float32).swappedAxes(1, headAxis).expandedDimensions(axis: -1)
    let sum = (maximum(scores, 0) * factors).sum(axis: 1) / sqrt(Float(heads * width))
    // A stable sort resolves equal scores by the earlier block position.
    let ranked = argSort(MLX.where(visible, -sum, Float.infinity), axis: -1)
    return MLX.sorted(ranked[.ellipsis, ..<topK], axis: -1).asType(.int32)
  }
}

// MARK: - DeepseekV4Attention

final class DeepseekV4Attention: Module {
  let config: any DeepseekV4Layout
  let ratio: Int
  let rotary: DeepseekV4Rotary
  let compressor: DeepseekV4Compressor?
  let indexer: DeepseekV4Indexer?

  @ModuleInfo(key: "wq_a") var queryA: Linear
  @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
  @ModuleInfo(key: "wq_b") var queryB: Linear
  @ModuleInfo var wkv: Linear
  @ModuleInfo(key: "kv_norm") var kvNorm: RMSNorm
  @ModuleInfo(key: "wo_a") var outputA: Module
  @ModuleInfo(key: "wo_b") var outputB: Linear
  @ParameterInfo(key: "attn_sink") var sinks: MLXArray

  init(_ config: any DeepseekV4Layout, layer: Int) {
    self.config = config
    ratio = config.ratios[layer]
    rotary = DeepseekV4Rotary(config, compressed: ratio != 0)
    if let flash = config as? DeepseekV4Configuration {
      compressor =
        ratio == 0 ? nil : DeepseekV4Compressor(flash, ratio: ratio, width: flash.headDim)
      indexer = ratio == groupedRatio ? DeepseekV4Indexer(flash) : nil
    } else {
      compressor = nil
      indexer = nil
    }
    let width = config.heads * config.headDim
    _queryA.wrappedValue = Linear(config.hiddenSize, config.queryRank, bias: false)
    _queryNorm.wrappedValue = RMSNorm(dimensions: config.queryRank, eps: config.epsilon)
    _queryB.wrappedValue = Linear(config.queryRank, width, bias: false)
    _wkv.wrappedValue = Linear(config.hiddenSize, config.headDim, bias: false)
    _kvNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.epsilon)
    _outputA.wrappedValue = HeadProjection(
      inputDims: width / config.groups, outputDims: config.outputRank, numHeads: config.groups
    )
    _outputB.wrappedValue = Linear(
      config.groups * config.outputRank, config.hiddenSize, bias: false)
    _sinks.wrappedValue = MLXArray.zeros([config.heads])
    super.init()
  }

  private func chunkSize(indices: MLXArray?, batch: Int) -> Int {
    let maximum = 32
    guard let indices, indices.dim(1) > config.indexTopK else { return maximum }
    return max(1, min(maximum, scoreLimit / batch / config.indexHeads / indices.dim(1)))
  }

  func callAsFunction(_ x: MLXArray, cache: DeepseekV4Cache) -> MLXArray {
    let batch = x.dim(0)
    let count = x.dim(1)
    let start = cache.offset
    let residual = queryNorm(queryA(x))
    let projected = queryB(residual).reshaped(batch, count, config.heads, config.headDim)
    let normalized = MLXFast.rmsNorm(projected, weight: .mlxNone, eps: config.epsilon)
    let queries = rotary(normalized.swappedAxes(1, headAxis), offset: start)
    let local = cache.appendLocal(
      rotary(kvNorm(wkv(x)), offset: start),
      window: config.window)
    let pooled = compressor?(x, cache: cache, pool: .attention, rotary: rotary)
    let indices = indexer?.compressor(x, cache: cache, pool: .index, rotary: rotary)

    let chunk = chunkSize(indices: indices, batch: batch)
    var results = [MLXArray]()
    for base in stride(from: 0, to: count, by: chunk) {
      let range = base..<min(base + chunk, count)
      let querySlice = queries[0..., 0..., range]
      let offset = start + base
      let queryPositions = MLXArray(offset..<(offset + range.count)).reshaped(-1, 1)
      let prior = local.dim(1) - count
      let left = max(0, prior + base + 1 - config.window)
      let right = prior + range.upperBound
      let window = local[0..., left..<right]
      let positions = MLXArray((start - prior + left)..<(start - prior + right))
      let mask = logicalAnd(
        positions .<= queryPositions, positions .> (queryPositions - config.window))
      let output: MLXArray
      if let pooled {
        let blocks = MLXArray(1..<(pooled.dim(1) + 1)) * ratio
        let visible = blocks .<= (queryPositions + 1)
        if let indexer, let indices, pooled.dim(1) > config.indexTopK {
          let selected = indexer.select(
            x[0..., range],
            residual: residual[0..., range],
            keys: indices,
            rotation: (rotary, offset),
            visible: visible)
          output = sparse(
            querySlice,
            window: (window, mask),
            pooled: pooled,
            selected: selected,
            positions: queryPositions)
        } else {
          output = attend(
            querySlice,
            rows: concatenated([window, pooled], axis: 1),
            mask: concatenated([mask, visible], axis: 1))
        }
      } else {
        output = attend(querySlice, rows: window, mask: mask)
      }
      if chunk < count { eval(output) }
      results.append(output)
    }

    let out = rotary(concatenated(results, axis: headAxis), offset: start, inverse: true)
    return project(out)
  }

  func project(_ out: MLXArray) -> MLXArray {
    let batch = out.dim(0)
    let count = out.dim(headAxis)
    let grouped =
      out
      .swappedAxes(1, headAxis)
      .reshaped(batch, count, config.groups, -1)
      .swappedAxes(1, headAxis)
    let projection = requiredDeepseekLayer(outputA as? any HeadProjecting)
    let projectedOutput = projection(grouped, transpose: true)
    return outputB(projectedOutput.swappedAxes(1, headAxis).reshaped(batch, count, -1))
  }

  func attend(
    _ querySlice: MLXArray,
    rows: MLXArray,
    mask: MLXArray
  ) -> MLXArray {
    let kv = rows.expandedDimensions(axis: 1)
    return MLXFast.scaledDotProductAttention(
      queries: querySlice,
      keys: kv,
      values: kv,
      scale: 1 / sqrt(Float(config.headDim)),
      mask: .array(mask),
      sinks: sinks.asType(querySlice.dtype))
  }

  func sparse(
    _ querySlice: MLXArray,
    window: (MLXArray, MLXArray),
    pooled: MLXArray,
    selected: MLXArray,
    positions: MLXArray
  ) -> MLXArray {
    let (local, mask) = window
    let (batch, heads, length, width) = querySlice.shape4
    let bases = MLXArray(0..<batch).reshaped(batch, 1, 1) * pooled.dim(1)
    let gathered = pooled.reshaped(-1, width)[maximum(selected, 0) + bases]
    let recent = broadcast(
      local.expandedDimensions(axis: 1), to: [batch, length, local.dim(1), width])
    let rows = concatenated([recent, gathered], axis: headAxis).reshaped(batch * length, -1, width)
    let visible = logicalAnd(selected .>= 0, (selected + 1) * ratio .<= (positions + 1))
    let expandedMask = broadcast(mask, to: [batch, length, local.dim(1)])
    let allowed = concatenated([expandedMask, visible], axis: headAxis).reshaped(
      batch * length, 1, 1, -1)
    let queries = querySlice.swappedAxes(1, headAxis).reshaped(batch * length, heads, 1, width)
    return attend(queries, rows: rows, mask: allowed)
      .reshaped(batch, length, heads, width)
      .swappedAxes(1, headAxis)
  }
}
