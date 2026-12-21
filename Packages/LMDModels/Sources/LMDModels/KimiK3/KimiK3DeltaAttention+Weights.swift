//
//  KimiK3DeltaAttention+Weights.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX

extension KimiK3DeltaAttention {
  /// Normalize tensors relative to the checkpoint's self_attn key.
  func checkpointWeights(_ source: [String: MLXArray]) throws -> [String: MLXArray] {
    var weights = source
    try packProjection(&weights)
    try packConvolution(&weights)
    let shapes: [String: [Int]] = [
      "qkv_proj": [KimiK3Dimensions.projections * width, hidden],
      "f_a_proj": [config.dimension, hidden],
      "f_b_proj": [width, config.dimension],
      "b_proj": [config.heads, hidden],
      "o_proj": [hidden, width],
    ]
    for (name, shape) in shapes {
      try validateLinear(name, in: weights, output: shape[0], input: shape[1])
    }
    if config.fullRankGate == .enabled {
      try validateLinear("g_proj", in: weights, output: width, input: hidden)
    } else {
      try validateLinear("g_a_proj", in: weights, output: config.dimension, input: hidden)
      try validateLinear("g_b_proj", in: weights, output: width, input: config.dimension)
    }
    for (name, count) in [("A_log", config.heads), ("dt_bias", width)] {
      guard let tensor = weights[name], tensor.dtype.isFloatingPoint,
        tensor.size == count || (name == "A_log" && tensor.size > count)
      else { throw KimiK3DeltaError.invalidWeight(name) }
      weights[name] = tensor.reshaped(-1)[0..<count].asType(.float32)
    }
    guard let norm = weights["o_norm.weight"], norm.dtype.isFloatingPoint,
      norm.shape == [config.dimension]
    else { throw KimiK3DeltaError.invalidWeight("o_norm.weight") }
    return weights
  }

  private func packProjection(_ weights: inout [String: MLXArray]) throws {
    let names = ["q_proj", "k_proj", "v_proj"]
    guard weights["qkv_proj.weight"] == nil else { return }
    for name in names {
      try validateLinear(name, in: weights, output: width, input: hidden)
    }
    for suffix in ["weight", "scales", "biases"] {
      let parts = names.compactMap { weights.removeValue(forKey: "\($0).\(suffix)") }
      guard !parts.isEmpty else { continue }
      guard parts.count == names.count,
        parts.allSatisfy({ part in
          part.shape == parts[0].shape && part.dtype == parts[0].dtype
        })
      else { throw KimiK3DeltaError.invalidWeight("qkv_proj.\(suffix)") }
      weights["qkv_proj.\(suffix)"] = concatenated(parts, axis: 0)
    }
  }

  private func packConvolution(_ weights: inout [String: MLXArray]) throws {
    let packed = "qkv_conv.conv.weight"
    if let tensor = weights[packed] {
      guard tensor.shape == [KimiK3Dimensions.projections * width, config.kernel, 1],
        tensor.dtype.isFloatingPoint
      else { throw KimiK3DeltaError.invalidWeight(packed) }
      return
    }
    let parts = try ["q", "k", "v"].map { prefix in
      let legacy = "\(prefix)_conv1d.weight"
      let current = "\(prefix)_conv.conv.weight"
      let tensor: MLXArray
      if let value = weights.removeValue(forKey: current) {
        tensor = value
      } else if let value = weights.removeValue(forKey: legacy),
        value.ndim == KimiK3Dimensions.tensorRank
      {
        tensor = value.transposed(0, KimiK3Dimensions.sequenceAxis, 1)
      } else {
        throw KimiK3DeltaError.invalidWeight(current)
      }
      guard tensor.shape == [width, config.kernel, 1], tensor.dtype.isFloatingPoint
      else { throw KimiK3DeltaError.invalidWeight(current) }
      return tensor
    }
    guard parts.allSatisfy({ $0.dtype == parts[0].dtype })
    else { throw KimiK3DeltaError.invalidWeight(packed) }
    weights[packed] = concatenated(parts, axis: 0)
  }

  private func validateLinear(
    _ name: String, in weights: [String: MLXArray], output: Int, input: Int
  ) throws {
    let key = "\(name).weight"
    guard let weight = weights[key], weight.ndim == KimiK3Dimensions.matrixRank,
      weight.dim(0) == output
    else { throw KimiK3DeltaError.invalidWeight(key) }
    let scales = weights["\(name).scales"]
    let biases = weights["\(name).biases"]
    if weight.dtype.isFloatingPoint {
      guard weight.dim(1) == input, scales == nil, biases == nil
      else { throw KimiK3DeltaError.invalidWeight(key) }
      return
    }
    let (packedBits, overflow) = weight.dim(1).multipliedReportingOverflow(by: UInt32.bitWidth)
    guard weight.dtype == .uint32, !overflow, packedBits.isMultiple(of: input),
      KimiK3Affine.supportedBits.contains(packedBits / input),
      let scales, let biases, scales.ndim == KimiK3Dimensions.matrixRank, scales.dim(0) == output,
      scales.dim(1) > 0, input.isMultiple(of: scales.dim(1)),
      KimiK3Affine.groups.contains(input / scales.dim(1)),
      scales.shape == biases.shape, scales.dtype == biases.dtype, scales.dtype.isFloatingPoint
    else { throw KimiK3DeltaError.invalidWeight(key) }
  }
}
