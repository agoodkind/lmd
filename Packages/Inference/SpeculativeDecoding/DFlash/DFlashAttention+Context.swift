//
//  DFlashAttention+Context.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXLMCommon
import MLXNN

private let log = AppLogger.logger(category: "DFlashAttentionContext")

extension DFlashAttention {
  private static let sequenceAxis = 2
  private static let headDimensionAxis = 3

  private typealias Projection = (keys: MLXArray, values: MLXArray)

  enum Context {
    case shared(ContextOnlyDraftKVCache?)
    case packed(ranges: [Range<Int>], caches: [ContextOnlyDraftKVCache])
  }

  func callAsFunction(
    _ hiddenStates: MLXArray,
    targetHidden: MLXArray,
    context: Context
  ) -> MLXArray {
    let batch = hiddenStates.dim(0)
    let blockLen = hiddenStates.dim(1)
    let queries = qNorm(qProj(hiddenStates).reshaped(batch, blockLen, nHeads, headDim))
      .transposed(0, Self.sequenceAxis, 1, Self.headDimensionAxis)

    func project(_ input: MLXArray) -> Projection {
      let shape = [input.dim(0), input.dim(1), nKVHeads, headDim]
      let keys = kNorm(kProj(input).reshaped(shape)).transposed(
        0, Self.sequenceAxis, 1, Self.headDimensionAxis)
      let values = vProj(input).reshaped(shape).transposed(
        0, Self.sequenceAxis, 1, Self.headDimensionAxis)
      return (keys, values)
    }
    let captured = project(targetHidden)
    let noise = project(hiddenStates)
    let output: MLXArray
    switch context {
    case .shared(let cache):
      output = attend(queries: queries, captured: captured, noise: noise, cache: cache)
    case let .packed(ranges, caches):
      let rows = ranges.enumerated().map { index, range in
        let row = index..<(index + 1)
        return attend(
          queries: queries[row],
          captured: (captured.keys[0..., 0..., range], captured.values[0..., 0..., range]),
          noise: (noise.keys[row], noise.values[row]),
          cache: caches[index])
      }
      output = concatenated(rows, axis: 0)
    }
    return oProj(
      output.transposed(0, Self.sequenceAxis, 1, Self.headDimensionAxis).reshaped(
        batch, blockLen, -1))
  }

  private func attend(
    queries: MLXArray, captured: Projection, noise: Projection, cache: ContextOnlyDraftKVCache?
  ) -> MLXArray {
    let offset = cache?.offset ?? 0
    let length = captured.keys.dim(Self.sequenceAxis)
    let queryOffset = offset + length
    let rotated = rope(captured.keys, offset: offset)
    cache?.appendContext(contextKeys: rotated, contextValues: captured.values, numPositions: length)
    let keys = concatenated(
      [cache?.keys ?? rotated, rope(noise.keys, offset: queryOffset)], axis: Self.sequenceAxis)
    let values = concatenated(
      [cache?.values ?? captured.values, noise.values], axis: Self.sequenceAxis)
    return MLXFast.scaledDotProductAttention(
      queries: rope(queries, offset: queryOffset),
      keys: keys,
      values: values,
      scale: scale,
      mask: mask(queries: queries.dim(Self.sequenceAxis), keys: keys.dim(Self.sequenceAxis))
    )
  }

  func mask(queries: Int, keys: Int) -> MLXFast.ScaledDotProductAttentionMaskMode {
    guard let window else { return .none }
    let positions = MLXArray((keys - queries)..<keys)[0..., .newAxis]
    let columns = MLXArray(0..<keys)
    // Noncausal draft positions can see later proposals inside the same window.
    let distance = columns - positions
    let upper = causal ? distance .<= 0 : distance .< window
    return .array(logicalAnd(upper, distance .> -window))
  }
}
