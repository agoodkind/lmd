//
//  RecurrentSnapshot.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import ArgumentParser
import MLX
import MLXLMCommon

public enum RecurrentSnapshot: String, ExpressibleByArgument, Sendable {
  case exact
  case int8

  // Legacy snapshots have neither a format tag nor a precision component in their fingerprint.
  var codec: String? { self == .int8 ? "int8_rowwise_last_axis_v1" : nil }

  private enum Invalid: Error { case geometry, values }

  private static let largestCode: Float = 127
  private static let minimumScale: Float = 1e-12
  private static let rank = 4

  struct Layout: Codable {
    let codec: String
    let shapes: [String: [Int]]

    func restore(
      _ arrays: inout [String: MLXArray], keys: [String], stateFormat: RecurrentStatePrecision
    ) throws {
      guard !keys.isEmpty, keys.count == shapes.count else { throw Invalid.geometry }
      var checks: [MLXArray] = []
      for key in keys {
        guard let shape = shapes[key], RecurrentSnapshot.valid(shape),
          let codes = arrays[key], codes.dtype == .int8, codes.shape == shape,
          let scale = arrays.removeValue(forKey: key + ".scale"),
          scale.dtype == .float32, scale.shape == Array(shape.dropLast()) + [1]
        else { throw Invalid.geometry }
        let values = codes.asType(.float32)
        let decoded = (values * scale).asType(stateFormat.dtype)
        checks.append(all(values .>= -RecurrentSnapshot.largestCode))
        checks.append(all(isFinite(scale) & (scale .> Float.zero)))
        checks.append(all(isFinite(decoded)))
        arrays[key] = decoded
      }
      try RecurrentSnapshot.validate(checks)
    }
  }

  private static func valid(_ shape: [Int]) -> Bool {
    shape.count == rank && shape.first == 1 && shape.allSatisfy { $0 > 0 }
  }

  private static func validate(_ checks: [MLXArray]) throws {
    let valid = all(stacked(checks))
    try checkedEval(valid)
    guard valid.item(Bool.self) else { throw Invalid.values }
  }

  func encode(
    _ arrays: inout [String: MLXArray], keys: [String], stateFormat: RecurrentStatePrecision
  ) throws -> Layout {
    guard let codec, !keys.isEmpty else { throw Invalid.geometry }
    var shapes: [String: [Int]] = [:]
    var checks: [MLXArray] = []
    for key in keys {
      guard let stored = arrays[key], stored.dtype == stateFormat.dtype, Self.valid(stored.shape)
      else {
        throw Invalid.geometry
      }
      let state = stored.asType(.float32)
      shapes[key] = state.shape
      let peak = abs(state).max(axis: -1, keepDims: true)
      let scale = maximum(peak / Self.largestCode, Self.minimumScale)
      checks.append(all(isFinite(state)))
      checks.append(all(isFinite(scale) & (scale .> Float.zero)))
      arrays[key] = clip(
        (state / scale).round(), min: -RecurrentSnapshot.largestCode, max: Self.largestCode
      ).asType(.int8)
      arrays[key + ".scale"] = scale
    }
    try Self.validate(checks)
    return Layout(codec: codec, shapes: shapes)
  }
}
