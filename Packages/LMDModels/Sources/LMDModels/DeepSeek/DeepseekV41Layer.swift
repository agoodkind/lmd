//
//  DeepseekV41Layer.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Match the activation rounding in mlx_lm.models.deepseek_v41. The cache retains
// the reconstructed rows in the activation type, independent of weight packing.
enum DeepseekV41Precision {
  private static let wideGroup = 32
  private static let compressedGroup = 16
  private static let peakFloor: Float = 1e-4
  private static let fp8Limit: Float = 448
  private static let fp4Limit: Float = 6
  private static let minimumScale: Float = 0x1p-9
  private static let radix: Float = 2

  private enum FP4: Float, CaseIterable {
    case four = 4
    case half = 0.5
    case one = 1
    case oneAndHalf = 1.5
    case six = 6
    case three = 3
    case two = 2
    case zero = 0
  }

  private static let codebook = FP4.allCases.map(\.rawValue).sorted()
  private static let midpoints = zip(codebook, codebook.dropFirst()).map { ($0 + $1) / radix }

  static func fp8(_ x: MLXArray) -> MLXArray {
    guard x.dim(-1).isMultiple(of: wideGroup) else { return x }
    let rows = x.asType(.float32).reshaped(-1, wideGroup)
    let peak = maximum(abs(rows).max(axis: -1, keepDims: true), peakFloor)
    let scale = pow(radix, ceil(log2(peak / fp8Limit)))
    let codes = toFP8(clip(rows / scale, min: -fp8Limit, max: fp8Limit))
    return (fromFP8(codes, dtype: .float32) * scale).reshaped(x.shape).asType(x.dtype)
  }

  static func fp4(_ x: MLXArray, compressed: Bool = false) -> MLXArray {
    let width = compressed ? compressedGroup : wideGroup
    guard x.dim(-1).isMultiple(of: width) else { return x }
    let rows = x.asType(.float32).reshaped(-1, width)
    let peak = abs(rows).max(axis: -1, keepDims: true)
    let scale: MLXArray
    if compressed {
      let raw = maximum(peak / fp4Limit, minimumScale)
      scale = fromFP8(toFP8(raw), dtype: .float32)
    } else {
      scale = pow(radix, ceil(log2(maximum(peak / fp4Limit, Float.leastNormalMagnitude))))
    }
    let magnitude = abs(rows) / scale
    var indices = MLXArray.zeros(rows.shape, dtype: .int32)
    // At a midpoint the nearest even index wins.
    let pair = 2
    for (index, threshold) in midpoints.enumerated() {
      let step =
        index.isMultiple(of: pair)
        ? magnitude .> threshold : magnitude .>= threshold
      indices += step.asType(.int32)
    }
    let table = MLXArray(codebook)
    return (sign(rows) * table[indices] * scale).reshaped(x.shape).asType(x.dtype)
  }
}

// MARK: - DeepseekV41Cache

final class DeepseekV41Cache: BaseKVCache {
  var local = DeepseekV4Cache()
  var pendingKV: MLXArray?
  var pendingGate: MLXArray?
  var compressed: MLXArray?
  var index: MLXArray?
  var history: [[Int]] = []

  override func innerState() -> [MLXArray] {
    local.innerState() + [pendingKV, pendingGate, compressed, index].compactMap(\.self)
  }

  override func copy() -> any KVCache {
    let copy = DeepseekV41Cache()
    copy.local = requiredDeepseekLayer(local.copy() as? DeepseekV4Cache)
    copy.offset = offset
    copy.pendingKV = pendingKV
    copy.pendingGate = pendingGate
    copy.compressed = compressed
    copy.index = index
    copy.history = history
    return copy
  }

  func pool(_ values: MLXArray, gates: MLXArray) -> MLXArray? {
    let kv = pendingKV.map { concatenated([$0, values], axis: 1) } ?? values
    let scores = pendingGate.map { concatenated([$0, gates], axis: 1) } ?? gates
    let pair = 2
    let tokenAxis = 2
    let end = kv.dim(1) - kv.dim(1) % pair
    let tail = MLXArray([end])
    pendingKV = end == kv.dim(1) ? nil : take(kv, tail, axis: 1)
    pendingGate = end == kv.dim(1) ? nil : take(scores, tail, axis: 1)
    guard end > 0 else { return nil }
    let shape = [kv.dim(0), end / pair, pair, kv.dim(-1)]
    let weights = softmax(scores[0..., ..<end].reshaped(shape), axis: tokenAxis)
    return (kv[0..., ..<end].reshaped(shape) * weights).sum(axis: tokenAxis)
  }
}

// MARK: - DeepseekV41Shared

final class DeepseekV41Shared {
  var compressed: MLXArray?
  var index: MLXArray?
  var selected: MLXArray?
  var candidates: MLXArray?
}

// MARK: - DeepseekV41Compressor

final class DeepseekV41Compressor: Module {
  @ModuleInfo var wkv: Linear
  @ModuleInfo var wgate: Linear?
  let norm: RMSNorm

  init(_ settings: DeepseekV41Configuration.Text, ratio: Int) {
    _wkv.wrappedValue = Linear(settings.hiddenSize, settings.headDim, bias: false)
    let pair = 2
    if ratio == pair {
      _wgate.wrappedValue = Linear(settings.hiddenSize, settings.headDim, bias: false)
    }
    norm = RMSNorm(dimensions: settings.headDim, eps: settings.epsilon)
    super.init()
  }

  func callAsFunction(_ x: MLXArray, cache: DeepseekV41Cache) -> MLXArray? {
    guard let wgate else { return norm(wkv(x)) }
    let features = x.asType(.float32)
    return cache.pool(wkv(features), gates: wgate(features)).map { norm($0.asType(x.dtype)) }
  }
}

// MARK: - DeepseekV41Indexer

final class DeepseekV41Indexer: Module {
  let config: DeepseekV41Configuration.Text
  let source: Bool
  let ratio: Int
  @ModuleInfo(key: "wq_b") var query: Linear
  @ModuleInfo(key: "weights_proj") var weights: Linear
  @ModuleInfo var wk: Linear?
  @ModuleInfo(key: "k_norm") var norm: RMSNorm?

  init(_ settings: DeepseekV41Configuration.Text, layer: Int) {
    config = settings
    source = settings.candidateSource == layer
    ratio = settings.ratios[layer]
    _query.wrappedValue = Linear(
      settings.queryRank, settings.indexHeads * settings.indexDim, bias: false)
    _weights.wrappedValue = Linear(settings.hiddenSize, settings.indexHeads, bias: false)
    if settings.kvSources.contains(layer) {
      _wk.wrappedValue = Linear(settings.headDim, settings.indexDim, bias: false)
      _norm.wrappedValue = RMSNorm(dimensions: settings.indexDim, eps: settings.epsilon)
    }
    super.init()
  }

  // The source ranks all visible rows. Later indexers restrict their search to its
  // highest-scoring blocks, including the newest visible block even if incomplete.
  func select(_ raw: MLXArray, start: Int, shared: DeepseekV41Shared) -> MLXArray {
    let (batch, count, total) = raw.shape3
    let lengths = floorDivide(MLXArray(start..<(start + count)) + 1, ratio).reshaped(-1, 1)
    let columns = MLXArray(0..<total)
    var scores = MLX.where(columns .< lengths, raw, -Float.infinity)
    let width = config.blockSize
    if source {
      let blocks = (total + width - 1) / width
      let padding = blocks * width - total
      var padded = scores
      if padding > 0 {
        let extra = MLXArray.full(
          [batch, count, padding], values: MLXArray(-Float.infinity))
        padded = concatenated([scores, extra], axis: -1)
      }
      let maxima = padded.reshaped(batch, count, blocks, width).max(axis: -1)
      let newest = floorDivide(lengths - 1, width)
      let final = MLX.where(MLXArray(0..<blocks) .== newest, Float.infinity, maxima)
      let ids = argSort(-final, axis: -1)[.ellipsis, ..<min(blocks, config.blockCount)]
      let valid = takeAlong(final, ids, axis: -1) .> -Float.infinity
      shared.candidates = putAlong(
        MLXArray.zeros(final.shape, dtype: .bool), ids, values: valid, axis: -1)
    } else if let candidates = shared.candidates {
      let mask = take(candidates, floorDivide(columns, width), axis: -1)
      scores = MLX.where(mask, scores, -Float.infinity)
    }
    let best = argSort(-scores, axis: -1)[.ellipsis, ..<min(config.indexTopK, total)]
    let valid = takeAlong(scores, best, axis: -1) .> -Float.infinity
    return MLX.sorted(MLX.where(valid, best.asType(.int32), -1), axis: -1)
  }

  func callAsFunction(
    _ x: MLXArray,
    residual: MLXArray,
    start: Int,
    shared: DeepseekV41Shared,
    rotary: DeepseekV4Rotary
  ) -> MLXArray? {
    guard let keys = shared.index else { return nil }
    let headAxis = 2
    let queriesByToken = query(residual).reshaped(
      x.dim(0), x.dim(1), config.indexHeads, config.indexDim)
    let rotated = rotary(queriesByToken.swappedAxes(1, headAxis), offset: start)
    let queries = DeepseekV41Precision.fp4(rotated).asType(.float32)
    let penultimate = -2
    let matrix = keys.asType(.float32).expandedDimensions(axis: 1).swappedAxes(-1, penultimate)
    let dot = maximum(matmul(queries, matrix), 0)
    let scale = 1 / sqrt(Float(config.indexHeads * config.indexDim))
    let factors = (weights(x).asType(.float32) * scale).asType(x.dtype).asType(.float32)
    let scores = (dot * factors.swappedAxes(1, headAxis).expandedDimensions(axis: -1)).sum(axis: 1)
    return select(scores, start: start, shared: shared)
  }
}

// MARK: - DeepseekV41Layer

final class DeepseekV41Layer: Module {
  let attn: DeepseekV4Attention
  let ffn: DeepseekV4MoE
  let compressor: DeepseekV41Compressor?
  let indexer: DeepseekV41Indexer?
  let engram: DeepseekV41Engram?
  @ModuleInfo(key: "attn_norm") var attentionNorm: RMSNorm
  @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm
  @ModuleInfo(key: "attn_hc") var attentionMix: DeepseekV4Mix
  @ModuleInfo(key: "ffn_hc") var ffnMix: DeepseekV4Mix

  init(_ settings: DeepseekV41Configuration.Text, layer: Int) {
    attn = DeepseekV4Attention(settings, layer: layer)
    ffn = DeepseekV4MoE(settings, layer: layer)
    compressor =
      settings.kvSources.contains(layer)
      ? DeepseekV41Compressor(settings, ratio: settings.ratios[layer]) : nil
    indexer =
      settings.indexSources.contains(layer) ? DeepseekV41Indexer(settings, layer: layer) : nil
    engram = settings.engramLayers.firstIndex(of: layer).map { table in
      DeepseekV41Engram(settings, table: table)
    }
    _attentionNorm.wrappedValue = RMSNorm(dimensions: settings.hiddenSize, eps: settings.epsilon)
    _ffnNorm.wrappedValue = RMSNorm(dimensions: settings.hiddenSize, eps: settings.epsilon)
    _attentionMix.wrappedValue = DeepseekV4Mix(settings)
    _ffnMix.wrappedValue = DeepseekV4Mix(settings)
    super.init()
  }

  private func share(
    _ x: MLXArray, cache: DeepseekV41Cache, shared: DeepseekV41Shared
  ) {
    guard let compressor, let wk = indexer?.wk, let norm = indexer?.norm else { return }
    if let latent = compressor(x, cache: cache) {
      let first = cache.compressed?.dim(1) ?? 0
      let values = attn.rotary(latent, offset: first, step: attn.ratio)
      let keys = attn.rotary(norm(wk(latent)), offset: first, step: attn.ratio)
      let kv = DeepseekV41Precision.fp4(values, compressed: true)
      let index = DeepseekV41Precision.fp4(keys)
      cache.compressed = cache.compressed.map { concatenated([$0, kv], axis: 1) } ?? kv
      cache.index = cache.index.map { concatenated([$0, index], axis: 1) } ?? index
    }
    shared.compressed = cache.compressed
    shared.index = cache.index
  }

  func attention(
    _ x: MLXArray, cache: DeepseekV41Cache, shared: DeepseekV41Shared
  ) -> MLXArray {
    let (batch, count, _) = x.shape3
    let start = cache.offset
    let config = attn.config
    let residual = attn.queryNorm(attn.queryA(x))
    let headAxis = 2
    let queriesByToken = attn.queryB(residual).reshaped(batch, count, config.heads, config.headDim)
    let queries = attn.rotary(queriesByToken.swappedAxes(1, headAxis), offset: start).asType(
      .float32)
    let kv = attn.rotary(attn.kvNorm(attn.wkv(x)), offset: start)
    let rows = cache.local.appendLocal(DeepseekV41Precision.fp8(kv), window: config.window)
    cache.offset = cache.local.offset
    let positions = MLXArray(start..<cache.offset).reshaped(-1, 1)
    let columns = MLXArray((cache.offset - rows.dim(1))..<cache.offset)
    let mask = logicalAnd(columns .<= positions, columns .> (positions - config.window))
    if attn.ratio != 0 {
      share(x, cache: cache, shared: shared)
      if let indexer {
        shared.selected = indexer(
          x, residual: residual, start: start, shared: shared, rotary: attn.rotary)
      }
    }
    let output: MLXArray
    if attn.ratio != 0, let pooled = shared.compressed, let selected = shared.selected {
      output = attn.sparse(
        queries,
        window: (rows.asType(.float32), mask),
        pooled: pooled.asType(.float32),
        selected: selected,
        positions: positions)
    } else {
      output = attn.attend(queries, rows: rows.asType(.float32), mask: mask)
    }
    let rotated = attn.rotary(output.asType(x.dtype), offset: start, inverse: true)
    return attn.project(DeepseekV41Precision.fp8(rotated))
  }

  func callAsFunction(
    _ input: MLXArray,
    previous: MLXArray,
    tokens: MLXArray,
    cache: DeepseekV41Cache,
    shared: DeepseekV41Shared
  ) -> (MLXArray, MLXArray) {
    let attention = attentionMix.mix(input, previous: previous) { x in
      self.attention(self.attentionNorm(x), cache: cache, shared: shared)
    }
    return ffnMix.mix(attention.output, previous: attention.pre) { x in
      self.ffn(self.ffnNorm(x), tokens: tokens)
    }
  }
}
