//
//  AttentionCacheFormat.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX

/// The serialized planes for one attention layer use independent key and value scales.
public enum AttentionCacheFormat: String, Codable, Sendable, CaseIterable {
  case bf16
  case int8
  case nvfp4

  private static let signedMaximum: Float = 127
  private static let minimumScale: Float = 1e-12
  private static let packedComponents = 8
  private static let tensorRank = 4
  private static let signedScaleWidth = 1
  private static let planePair = 2
  public static let nvfp4GroupSize = 16
  public static let nvfp4Bits = 4

  public var serializedName: String {
    switch self {
    case .bf16: "BF16AttentionCache.v1"
    case .int8: "SignedInt8AttentionCache.v1"
    case .nvfp4: "Qwen4NVFP4Cache.v1"
    }
  }

  public var arrayCount: Int { self == .bf16 ? Self.planePair : Self.planePair * Self.planePair }

  public func validate(kvHeads: Int, headDim: Int) throws(AttentionStateError) {
    guard kvHeads > 0, headDim > 0, kvHeads <= Int(Int32.max) / headDim else {
      throw AttentionStateError(
        "Use positive attention head counts and widths within MLX tensor limits.")
    }
    if self == .nvfp4, !headDim.isMultiple(of: Self.nvfp4GroupSize) {
      throw AttentionStateError("Qwen4 NVFP4 requires head widths divisible by 16.")
    }
  }

  public func accepts(
    _ arrays: [MLXArray],
    length: Int,
    heads: Int,
    width: Int
  ) -> Bool {
    guard length > 0, length <= Int32.max, arrays.count == arrayCount,
      arrays[0].ndim == Self.tensorRank, arrays[0].dim(0) > 0
    else { return false }
    let shape = [arrays[0].dim(0), heads, length]
    if self == .bf16 {
      return arrays.allSatisfy { $0.dtype == .bfloat16 && $0.shape == shape + [width] }
    }
    let packed = self == .nvfp4
    let codes = shape + [packed ? width / Self.packedComponents : width]
    let scales = shape + [packed ? width / Self.nvfp4GroupSize : Self.signedScaleWidth]
    for index in [0, Self.planePair] {
      guard arrays[index].dtype == (packed ? .uint32 : .int8), arrays[index].shape == codes,
        arrays[index + 1].dtype == (packed ? .uint8 : .float32),
        arrays[index + 1].shape == scales
      else { return false }
    }
    return true
  }

  /// Check each saved row before installing it in a live cache.
  public func validateContents(_ state: [MLXArray]) throws {
    guard !state.isEmpty else { return }
    switch self {
    case .bf16:
      let valid = all(stacked(state.map { all(isFinite($0)) }))
      try checkedEval(valid)
      guard valid.item(Bool.self) else {
        throw AttentionStateError("Nonfinite BF16 attention state.")
      }
    case .int8:
      let checks = [0, Self.planePair].flatMap { index in
        let scale = state[index + 1]
        let low = state[index].min(axis: -1, keepDims: true).asType(.float32)
        let high = state[index].max(axis: -1, keepDims: true).asType(.float32)
        return [
          all(low .>= -Self.signedMaximum),
          all(isFinite(scale) & (scale .> Float.zero)),
          all(isFinite(maximum(-low, high) * scale)),
        ]
      }
      let valid = all(stacked(checks))
      try checkedEval(valid)
      guard valid.item(Bool.self) else {
        throw AttentionStateError("Invalid INT8 codes or scales.")
      }
    case .nvfp4:
      break
    }
  }

  public func encode(keys: MLXArray, values: MLXArray) -> [MLXArray] {
    switch self {
    case .bf16:
      return [keys.asType(.bfloat16), values.asType(.bfloat16)]
    case .int8:
      return signedPlanes(keys) + signedPlanes(values)
    case .nvfp4:
      return packedPlanes(keys) + packedPlanes(values)
    }
  }

  private func signedPlanes(_ input: MLXArray) -> [MLXArray] {
    let row = input.asType(.float32)
    let peak = abs(row).max(axis: -1, keepDims: true)
    let scale = maximum(peak / Self.signedMaximum, Self.minimumScale)
    let codes = clip((row / scale).round(), min: -Self.signedMaximum, max: Self.signedMaximum)
    return [codes.asType(.int8), scale]
  }

  private func packedPlanes(_ input: MLXArray) -> [MLXArray] {
    let packed = quantized(
      input, groupSize: Self.nvfp4GroupSize, bits: Self.nvfp4Bits, mode: .nvfp4)
    return [packed.wq, packed.scales]
  }

  public func decode(_ arrays: [MLXArray], dtype: DType) -> (MLXArray, MLXArray) {
    if self == .bf16 { return (arrays[0].asType(dtype), arrays[1].asType(dtype)) }
    func unpack(_ index: Int) -> MLXArray {
      if self == .int8 {
        return (arrays[index].asType(.float32) * arrays[index + 1]).asType(dtype)
      }
      return dequantized(
        arrays[index],
        scales: arrays[index + 1],
        biases: nil,
        groupSize: Self.nvfp4GroupSize,
        bits: Self.nvfp4Bits,
        mode: .nvfp4,
        dtype: dtype)
    }
    return (unpack(0), unpack(Self.planePair))
  }
}

// MARK: - AttentionStateError

public struct AttentionStateError: Error {
  public let message: String

  init(_ message: String) { self.message = message }
}
