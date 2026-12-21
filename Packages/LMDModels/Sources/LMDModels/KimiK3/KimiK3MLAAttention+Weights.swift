//
//  KimiK3MLAAttention+Weights.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX

extension KimiK3MLAAttention {
  /// Convert the source checkpoint's fused per-head projection into loader keys.
  func checkpointWeights(_ source: [String: MLXArray]) throws -> [String: MLXArray] {
    var weights = source
    let fusedKey = "kv_b_proj.weight"
    let rows = config.heads * (config.contentWidth + config.valueWidth)
    if let fused = weights.removeValue(forKey: fusedKey) {
      guard fused.ndim == KimiK3Dimensions.matrixRank, fused.dim(0) == rows,
        weights["embed_q.weight"] == nil, weights["unembed_out.weight"] == nil
      else { throw KimiK3MLAError.invalidWeight(fusedKey) }
      if fused.dtype == .uint32 {
        try splitQuantized(fused, weights: &weights)
      } else {
        guard fused.dtype.isFloatingPoint, fused.dim(1) == config.kvRank,
          weights["kv_b_proj.scales"] == nil, weights["kv_b_proj.biases"] == nil
        else { throw KimiK3MLAError.invalidWeight(fusedKey) }
        for (name, part) in splitProjection(fused) { weights["\(name).weight"] = part }
      }
    }
    try validateProjection(
      "embed_q", weights: weights, output: config.kvRank, input: config.contentWidth)
    try validateProjection(
      "unembed_out", weights: weights, output: config.valueWidth, input: config.kvRank)
    return weights
  }

  private func splitProjection(_ fused: MLXArray) -> [(String, MLXArray)] {
    let width = config.contentWidth + config.valueWidth
    let heads = fused.reshaped(config.heads, width, config.kvRank)
    let key = contiguous(
      heads[0..., 0..<config.contentWidth, 0...].swappedAxes(-1, KimiK3Dimensions.penultimateAxis))
    let value = contiguous(heads[0..., config.contentWidth..<width, 0...])
    return [("embed_q", key), ("unembed_out", value)]
  }

  private func splitQuantized(_ fused: MLXArray, weights: inout [String: MLXArray]) throws {
    let key = "kv_b_proj.weight"
    let originalScales = weights.removeValue(forKey: "kv_b_proj.scales")
    let originalBiases = weights.removeValue(forKey: "kv_b_proj.biases")
    let metadata = try affineGeometry(
      fused, scales: originalScales, biases: originalBiases, input: config.kvRank, key: key)
    let dense = dequantized(
      fused,
      scales: metadata.scales,
      biases: metadata.biases,
      groupSize: metadata.group,
      bits: metadata.bits)
    // Transposing the key projection changes the axis that carries quantization groups.
    guard config.contentWidth.isMultiple(of: metadata.group)
    else { throw KimiK3MLAError.invalidWeight(key) }
    for (name, part) in splitProjection(dense) {
      let (weight, scales, biases) = quantized(part, groupSize: metadata.group, bits: metadata.bits)
      weights["\(name).weight"] = weight
      weights["\(name).scales"] = scales
      weights["\(name).biases"] = biases
    }
  }

  private func validateProjection(
    _ name: String, weights: [String: MLXArray], output: Int, input: Int
  ) throws {
    let key = "\(name).weight"
    guard let weight = weights[key], weight.ndim == KimiK3Dimensions.tensorRank,
      weight.dim(0) == config.heads, weight.dim(1) == output
    else { throw KimiK3MLAError.invalidWeight(key) }
    let scales = weights["\(name).scales"]
    let biases = weights["\(name).biases"]
    if weight.dtype == .uint32 {
      _ = try affineGeometry(weight, scales: scales, biases: biases, input: input, key: key)
    } else {
      guard weight.dtype.isFloatingPoint, weight.dim(-1) == input, scales == nil, biases == nil
      else { throw KimiK3MLAError.invalidWeight(key) }
    }
  }

  private struct Geometry {
    let scales: MLXArray
    let biases: MLXArray
    let group: Int
    let bits: Int
  }
  private func affineGeometry(
    _ weight: MLXArray, scales: MLXArray?, biases: MLXArray?, input: Int, key: String
  ) throws -> Geometry {
    let (packedBits, overflow) = weight.dim(-1).multipliedReportingOverflow(by: UInt32.bitWidth)
    guard !overflow, packedBits.isMultiple(of: input), let scales, let biases,
      scales.ndim == weight.ndim, scales.shape.dropLast() == weight.shape.dropLast(),
      scales.shape == biases.shape, scales.dtype == biases.dtype, scales.dtype.isFloatingPoint,
      scales.dim(-1) > 0, input.isMultiple(of: scales.dim(-1))
    else { throw KimiK3MLAError.invalidWeight(key) }
    let group = input / scales.dim(-1)
    let bits = packedBits / input
    guard KimiK3Affine.groups.contains(group), KimiK3Affine.supportedBits.contains(bits)
    else { throw KimiK3MLAError.invalidWeight(key) }
    return Geometry(scales: scales, biases: biases, group: group, bits: bits)
  }
}
