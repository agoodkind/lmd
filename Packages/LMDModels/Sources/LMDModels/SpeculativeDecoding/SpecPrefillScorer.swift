//
//  SpecPrefillScorer.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX

/// Use one scorer per draft request. Submit all full-history attention layers for
/// step zero, then all layers for step one, and continue in decode order.
public final class SpecPrefillScorer {
  public static let defaultLookahead = 8
  private static let poolWidth = 13
  private static let tileElements = 1 << 20
  private let tokenCount: Int
  private let tileHeads: Int
  private var activeStep = -1
  private var best: MLXArray?
  private var completed: MLXArray?

  /// Limit each score matrix to 4 MiB of Float32 values or one head, whichever is larger.
  private static func headLimit(tokenCount: Int) throws -> Int {
    guard tokenCount > 0, tokenCount <= Int(Int32.max) - poolWidth else {
      throw SpecPrefillSelectionError("Check the draft prompt length and attention tile size.")
    }
    return max(1, tileElements / (tokenCount + poolWidth))
  }

  /// Reserve the largest scoring workspace for any suffix up to the specified length.
  public static func maximumWorkspaceBytes(tokenCount: Int, queryHeads: Int) throws -> Int64 {
    var length = tokenCount
    var peak: Int64 = 0
    repeat {
      let bytes = try workspaceBytes(tokenCount: length, queryHeads: queryHeads)
      peak = max(peak, bytes)
      // Within a fixed head count the longest suffix uses the most memory.
      // Jump to the longest shorter suffix that fits at least one more head.
      let heads = try headLimit(tokenCount: length)
      if heads >= queryHeads { break }
      length = tileElements / (heads + 1) - poolWidth
    } while length > 0
    return peak
  }

  /// Peak tensor budget for scoring, excluding model weights, attention inputs and KV storage.
  private static func workspaceBytes(tokenCount: Int, queryHeads: Int) throws -> Int64 {
    guard queryHeads > 0, queryHeads <= Int32.max else {
      throw SpecPrefillSelectionError("Specify a positive draft attention head count.")
    }
    let heads = try Int64(min(queryHeads, headLimit(tokenCount: tokenCount)))
    let length = Int64(tokenCount)
    func product(_ lhs: Int64, _ rhs: Int64) throws -> Int64 {
      let (result, overflow) = lhs.multipliedReportingOverflow(by: rhs)
      guard !overflow else {
        throw SpecPrefillSelectionError("The attention workspace size exceeds Int64.")
      }
      return result
    }
    // Eight matrices cover the product, scaling, cast, softmax, padding, prefix sum,
    // difference and division. Only the padding and prefix sum need extra columns.
    let matrixCount: Int64 = 8
    let paddedMatrices: Int64 = 2
    let matrices = try product(heads, matrixCount * length + paddedMatrices * Int64(poolWidth))
    // Keep the completed sum, current step maximum, tile maximum and both reduction inputs.
    let vectorCount: Int64 = 5
    let vectors = vectorCount * length
    guard matrices <= Int64.max - vectors else {
      throw SpecPrefillSelectionError("The attention workspace size exceeds Int64.")
    }
    return try product(matrices + vectors, Int64(MemoryLayout<Float>.stride))
  }

  init(tokenCount: Int) throws {
    self.tokenCount = tokenCount
    self.tileHeads = try Self.headLimit(tokenCount: tokenCount)
  }

  /// Supply one post-rotation query per head and the corresponding key history.
  /// Keys start at the first scored token. Ignore any later lookahead positions.
  func record(queries: MLXArray, keys: MLXArray, step: Int) throws {
    try Task.checkCancellation()
    guard step >= 0, step < Self.defaultLookahead, step == activeStep || step == activeStep + 1
    else {
      throw SpecPrefillSelectionError("Record consecutive draft steps starting at zero.")
    }
    let rank = 4
    let sequenceAxis = 2
    let featureAxis = 3
    guard queries.ndim == rank, keys.ndim == rank, queries.dim(0) == 1, keys.dim(0) == 1,
      queries.dim(sequenceAxis) == 1, keys.dim(sequenceAxis) >= tokenCount,
      queries.dim(1) > 0, keys.dim(1) > 0, queries.dim(1).isMultiple(of: keys.dim(1)),
      queries.dim(featureAxis) > 0, queries.dim(featureAxis) == keys.dim(featureAxis),
      [DType.float16, .bfloat16, .float32].contains(queries.dtype), queries.dtype == keys.dtype
    else {
      throw SpecPrefillSelectionError(
        "Provide matching floating-point queries [1,H,1,D] and full prompt keys [1,KV,N,D].")
    }
    var layerBest = step == activeStep ? best : nil
    let kvHeads = keys.dim(1)
    let group = queries.dim(1) / kvHeads
    let dimension = keys.dim(featureAxis)
    let scale = 1 / sqrt(Float(dimension))
    let grouped = queries.reshaped(kvHeads, group, dimension)

    // M5 matrix products round Float32 operands to TF32. One query per key head
    // selects matrix-vector multiplication and preserves all Float32 input bits.
    let queryWidth = queries.dtype == .float32 ? 1 : min(group, tileHeads)
    let headsPerTile = tileHeads / queryWidth
    let keyWidthAxis = 2
    for start in stride(from: 0, to: kvHeads, by: headsPerTile) {
      let heads = start..<min(kvHeads, start + headsPerTile)
      let transposed = keys[0, heads, ..<tokenCount, 0...].transposed(0, keyWidthAxis, 1)
      for first in stride(from: 0, to: group, by: queryWidth) {
        try Task.checkCancellation()
        let slice = first..<min(group, first + queryWidth)
        let query = grouped[heads, slice, 0...]
        let logits = (matmul(query, transposed) * scale).reshaped(-1, tokenCount)
        let weights = softmax(logits.asType(.float32), axis: -1, precise: true)
        let pooled = smooth(weights).max(axis: 0)
        let reduced = layerBest.map { maximum($0, pooled) } ?? pooled
        // Evaluation releases intermediate attention matrices before the next tile.
        try checkedEval(reduced)
        layerBest = reduced
      }
    }

    if step != activeStep, let best {
      let total = completed.map { $0 + best } ?? best
      try checkedEval(total)
      completed = total
    }
    best = layerBest
    activeStep = step
  }

  /// Return the mean across lookahead steps after maximizing over heads and layers.
  func importance() throws -> [Float] {
    try Task.checkCancellation()
    guard activeStep == Self.defaultLookahead - 1, let best else {
      throw SpecPrefillSelectionError(
        "Capture a full-history attention layer for every draft step.")
    }
    let mean = (completed.map { $0 + best } ?? best) / Float(Self.defaultLookahead)
    try checkedEval(mean)
    let values = mean.asArray(Float.self)
    guard values.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
      throw SpecPrefillSelectionError("The draft produced invalid attention scores.")
    }
    return values
  }

  private func smooth(_ weights: MLXArray) -> MLXArray {
    let halves = 2
    let radius = Self.poolWidth / halves
    // One extra leading zero supplies the first prefix sum. Edge windows include zero padding.
    let prefix = cumsum(padded(weights, widths: [0, [radius + 1, radius]]), axis: -1)
    return (prefix[0..., Self.poolWidth...] - prefix[0..., ..<tokenCount]) / Float(Self.poolWidth)
  }
}
