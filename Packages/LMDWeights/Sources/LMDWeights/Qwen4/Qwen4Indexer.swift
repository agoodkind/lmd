//
//  Qwen4Indexer.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXNN

/// Image and video positions rotate only the leading dimensions of each head.
public struct Qwen4Rotary {
  private let cosine: MLXArray
  private let sine: MLXArray

  var phases: MLXArray { concatenated([cosine, sine], axis: -1) }

  public init(cosine: MLXArray, sine: MLXArray) {
    self.cosine = cosine
    self.sine = sine
  }

  private static let components = 2

  // Each complete block takes the coordinates of its first token in the full cache.
  static func blockStarts(_ phases: MLXArray, ratio: Int) -> Qwen4Rotary {
    let first = MLXArray(0..<(phases.dim(1) / ratio)) * ratio
    let angles = take(phases, first, axis: 1).split(parts: Self.components, axis: -1)
    return Qwen4Rotary(cosine: angles[0], sine: angles[1])
  }

  public func apply(_ input: MLXArray) -> MLXArray {
    let width = cosine.dim(-1)
    let rotated = input[.ellipsis, ..<width]
    let halves = rotated.split(parts: Self.components, axis: -1)
    let swapped = concatenated([-halves[1], halves[0]], axis: -1)
    let prefix =
      rotated * cosine.expandedDimensions(axis: 1) + swapped
      * sine.expandedDimensions(axis: 1)
    if input.dim(-1) == width { return prefix }
    return concatenated([prefix, input[.ellipsis, width...]], axis: -1)
  }
}

// MARK: - Qwen4Indexer

public final class Qwen4Indexer: Module {
  let args: Qwen4MoEConfiguration
  @ModuleInfo(key: "index_qk_proj") var projection: Linear
  @ModuleInfo(key: "q_layernorm") var queryNorm: RMSNorm
  @ModuleInfo(key: "k_layernorm") var keyNorm: RMSNorm
  let rope: RoPE
  let blockRope: RoPE

  init(_ config: Qwen4MoEConfiguration) {
    args = config
    let dim = config.indexerHeadDim
    _projection.wrappedValue = Linear(
      config.hiddenSize,
      (config.indexerNHeads + 1) * dim,
      bias: false)
    _queryNorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
    _keyNorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
    rope = RoPE(dimensions: config.rotaryDim, base: config.ropeParameters.ropeTheta)
    blockRope = RoPE(
      dimensions: config.rotaryDim,
      base: config.ropeParameters.ropeTheta,
      scale: Float(config.indexerCompressRatio))
  }

  // The cache stores the original key and position for every token. A block can span chunks.
  public struct History {
    private let keys: MLXArray
    private let phases: MLXArray?
    public var count: Int { keys.dim(1) }

    public init(
      keys: MLXArray,
      rotary: Qwen4Rotary?,
      update: (MLXArray, MLXArray) -> (MLXArray, MLXArray)
    ) {
      let raw = keys.expandedDimensions(axis: 1)
      let positions = rotary?.phases.expandedDimensions(axis: 1)
      let (stored, values) = update(raw, positions ?? raw)
      self.keys = stored.squeezed(axis: 1)
      phases = positions == nil ? nil : values.squeezed(axis: 1)
    }

    public func pooledKeys(ratio: Int, normalize: (MLXArray) -> MLXArray) -> MLXArray {
      let blocks = count / ratio
      let complete = keys[0..., ..<(blocks * ratio), 0...]
      let blockAxis = 2
      let segments = complete.reshaped(keys.dim(0), blocks, ratio, keys.dim(-1))
      let pooled = segments.asType(.float32).mean(axis: blockAxis).asType(keys.dtype)
      let normalized = normalize(pooled)
      guard let phases else { return normalized }
      let grouped = Qwen4Rotary.blockStarts(phases, ratio: ratio)
      return grouped.apply(normalized.expandedDimensions(axis: 1)).squeezed(axis: 1)
    }
  }

  func scores(
    _ projected: MLXArray,
    rotary: Qwen4Rotary?,
    update: (MLXArray, MLXArray) -> (MLXArray, MLXArray)
  ) -> MLXArray? {
    let (batch, length, _) = projected.shape3
    let dim = args.indexerHeadDim
    let ratio = args.indexerCompressRatio
    let split = args.indexerNHeads * dim
    let history = History(keys: projected[.ellipsis, split...], rotary: rotary, update: update)
    let sequenceAxis = 2
    guard history.count / ratio > args.indexerBudget / ratio else { return nil }
    let pooled = history.pooledKeys(ratio: ratio, normalize: keyNorm.callAsFunction)
    let queryHeads = projected[.ellipsis, ..<split].reshaped(batch, length, args.indexerNHeads, dim)
    let normalized = queryNorm(queryHeads).swappedAxes(1, sequenceAxis)
    let queries: MLXArray
    let keys: MLXArray
    if let rotary {
      keys = pooled.asType(.float32)
      queries = rotary.apply(normalized)
    } else {
      keys = blockRope(pooled).asType(.float32)
      queries = rope(normalized, offset: history.count - length)
    }
    let dot = matmul(queries.asType(.float32), keys.swappedAxes(1, sequenceAxis)[0..., .newAxis])
    return maximum(dot, 0).sum(axis: 1) / sqrt(Float(dim))
  }

  private static func topBlocks(_ scores: MLXArray, count: Int) -> MLXArray {
    argPartition(-scores, kth: count - 1, axis: -1)[.ellipsis, ..<count].asType(.int32)
  }

  // During single-token decode every complete block is visible to the final query.
  public static func decodeRows(scores: MLXArray, total: Int, budget: Int, ratio: Int) -> MLXArray {
    let chosen = topBlocks(scores, count: budget / ratio)
    let ordered = MLX.sorted(chosen, axis: -1)
    let expanded = ordered[.ellipsis, .newAxis] * ratio + MLXArray(0..<ratio)
    let rows = expanded.reshaped(scores.dim(0), 1, budget)
    let tail = total % ratio
    guard tail > 0 else { return rows }
    let last = broadcast(MLXArray((total - tail)..<total), to: [scores.dim(0), 1, tail])
    return concatenated([rows, last], axis: -1)
  }

  // Each query selects whole blocks plus the visible part of its unfinished block.
  public static func mask(scores: MLXArray, total: Int, budget: Int, ratio: Int) -> MLXArray {
    let (batch, length, blocks) = scores.shape3
    let count = budget / ratio
    let positions = MLXArray((total - length)..<total)[.newAxis, 0..., .newAxis]
    let complete = floorDivide(positions + 1, ratio)
    let allowed = MLXArray(0..<blocks) .< complete
    let ranked = MLX.where(allowed, scores, -Float.infinity)
    let indices = topBlocks(ranked, count: count)
    let selected = putAlong(
      MLXArray.zeros([batch, length, blocks + 1], dtype: .bool),
      indices,
      values: MLXArray(true),
      axis: -1)
    let tokens = MLXArray(0..<total)
    let groups = floorDivide(tokens, ratio)
    let picked = take(selected, groups, axis: -1)
    let visible = logicalOr(picked, groups .== complete)
    return logicalAnd(visible, tokens .<= positions).expandedDimensions(axis: 1)
  }
}
