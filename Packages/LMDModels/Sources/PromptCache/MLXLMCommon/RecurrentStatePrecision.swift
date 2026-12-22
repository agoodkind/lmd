//
//  RecurrentStatePrecision.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX

/// Gated delta layers compute in Float32 and can store the next state in BFloat16.
public enum RecurrentStatePrecision: String, Codable, Sendable {
  case bf16
  case fp32

  private static let matrixRank = 4

  public var dtype: DType { self == .bf16 ? .bfloat16 : .float32 }

  func store(_ delta: MLXArray) -> MLXArray {
    guard delta.ndim == Self.matrixRank, delta.dtype.isFloatingPoint else { return delta }
    return delta.asType(dtype)
  }
}
