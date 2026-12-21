//
//  KeywiseGatedDelta.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon

/// GLM-5 Next and Kimi K3 compute a different decay for each key coordinate.
struct KeywiseGatedDelta {
  let forget: MLXArray
  let beta: MLXArray
  let aLog: MLXArray
  let dtBias: MLXArray
  let lowerBound: Float?

  func callAsFunction(
    query: MLXArray,
    key: MLXArray,
    value: MLXArray,
    state: MLXArray?,
    mask: MLXArray? = nil
  ) -> (MLXArray, MLXArray) {
    let width = forget.dim(-1)
    return gatedDeltaOps(
      q: (unit(query) / sqrt(Float(width))).asType(query.dtype),
      k: unit(key).asType(key.dtype),
      v: value,
      g: decay(width: width),
      beta: sigmoid(beta),
      state: state,
      mask: mask)
  }

  private func unit(_ input: MLXArray) -> MLXArray {
    let epsilon: Float = 1e-6
    let value = input.asType(.float32)
    return value * rsqrt((value * value).sum(axis: -1, keepDims: true) + epsilon)
  }

  private func decay(width: Int) -> MLXArray {
    let headAxis = -2
    let heads = forget.dim(headAxis)
    let rate = exp(aLog.asType(.float32)).reshaped(1, 1, heads, 1)
    let shifted = forget.asType(.float32) + dtBias.asType(.float32).reshaped(heads, width)
    if let lowerBound {
      return exp(lowerBound * sigmoid(rate * shifted))
    }
    let softplus = maximum(shifted, 0) + log1p(exp(-abs(shifted)))
    return exp(-rate * softplus)
  }
}
