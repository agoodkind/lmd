//
//  DeepseekV4Cache.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

/// A layer saves one local key/value history and up to two independent pools.
/// Each pool keeps completed rows, an incomplete group and the previous overlap.
final class DeepseekV4Cache: BaseKVCache {
  private static let bufferCount = 11

  enum Pool: Int {
    case attention = 1
    case index = 6
  }

  // A generic ArraysCache snapshot cannot restore the pooling layout or rotary offset.
  private var buffers = [MLXArray?](repeating: nil, count: DeepseekV4Cache.bufferCount)

  subscript(index: Int) -> MLXArray? {
    get { buffers[index] }
    set { buffers[index] = newValue }
  }

  override func innerState() -> [MLXArray] {
    buffers.compactMap(\.self)
  }

  override func copy() -> any KVCache {
    let result = DeepseekV4Cache()
    result.buffers = buffers.map { $0?[.ellipsis] }
    result.offset = offset
    return result
  }

  func appendLocal(_ rows: MLXArray, window: Int) -> MLXArray {
    let all = self[0].map { concatenated([$0, rows], axis: 1) } ?? rows
    let start = max(0, all.dim(1) - window)
    self[0] = start == 0 ? all : take(all, MLXArray(start..<all.dim(1)), axis: 1)
    offset += rows.dim(1)
    return all
  }

  func append(
    _ values: MLXArray,
    gates: MLXArray,
    bias: MLXArray,
    pool: Pool,
    transform: (MLXArray, Int) -> MLXArray
  ) -> MLXArray? {
    let overlapRatio = 4
    let pairSize = 2
    let tokenAxis = 2
    let slot = pool.rawValue
    let scoreSlot = slot + pairSize
    let previousValues = scoreSlot + 1
    let previousScores = previousValues + 1
    let ratio = bias.dim(0)
    let width = values.dim(-1)
    let pending = self[slot + 1]?.dim(1) ?? 0
    let groups = (pending + values.dim(1)) / ratio
    let end = groups * ratio

    func accumulate(_ input: MLXArray, at index: Int) -> MLXArray {
      let all = self[index].map { concatenated([$0, input], axis: 1) } ?? input
      if end == 0 {
        self[index] = all
      } else {
        self[index] =
          end < all.dim(1) ? take(all, MLXArray(end..<all.dim(1)), axis: 1) : nil
      }
      return all
    }
    let raw = accumulate(values, at: slot + 1)
    let scores = accumulate(gates, at: scoreSlot)
    guard groups > 0 else { return self[slot] }

    func windows(_ input: MLXArray, at index: Int, padding: Float) -> MLXArray {
      let grouped = input[0..., ..<end].reshaped(values.dim(0), groups, ratio, width)
      guard ratio == overlapRatio else { return grouped }
      // The previous group's first half competes with this group's second half.
      let mid = width / pairSize
      let first = grouped[.ellipsis, ..<mid]
      let previous =
        self[index]
        ?? MLXArray.full(
          [values.dim(0), 1, ratio, mid], values: MLXArray(padding), dtype: values.dtype)
      self[index] = take(first, MLXArray([groups - 1]), axis: 1)
      let shifted = concatenated([previous, first], axis: 1)[0..., ..<groups]
      return concatenated([shifted, grouped[.ellipsis, mid...]], axis: tokenAxis)
    }
    let keys = windows(raw, at: previousValues, padding: 0)
    let logits = windows(scores, at: previousScores, padding: -.infinity)
    let positions =
      ratio == overlapRatio
      ? bias.reshaped(ratio, pairSize, -1).swappedAxes(0, 1).reshaped(pairSize * ratio, -1) : bias
    let weights: MLXArray
    if ratio == overlapRatio {
      weights = softmax(logits + positions.asType(logits.dtype), axis: tokenAxis, precise: true)
    } else {
      weights = softmax(logits.asType(.float32) + positions.asType(.float32), axis: tokenAxis)
    }
    let pooled = (keys * weights.asType(keys.dtype)).sum(axis: tokenAxis)
    let next = transform(pooled, self[slot]?.dim(1) ?? 0)
    let all = self[slot].map { concatenated([$0, next], axis: 1) } ?? next
    self[slot] = all
    return all
  }
}
