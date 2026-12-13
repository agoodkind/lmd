//
//  LlamaPartitionWeights.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import SwiftLMCore

private let log = AppLogger.logger(category: "LlamaPartitionWeights")

struct LlamaPartitionWeights {
  typealias Invalid = LlamaPartition.InvalidInput

  enum Matrix {
    case affine(MLXArray, MLXArray, MLXArray, LlamaQuantization.Affine)
    case dense(MLXArray)

    func callAsFunction(_ input: MLXArray) -> MLXArray {
      switch self {
      case .dense(let weight):
        return matmul(input, weight.T)
      case let .affine(weight, scales, biases, settings):
        return quantizedMM(
          input,
          weight,
          scales: scales,
          biases: biases,
          transpose: true,
          groupSize: settings.groupSize,
          bits: settings.bits,
          mode: .affine
        )
      }
    }

    func rows(_ indices: MLXArray) -> MLXArray {
      switch self {
      case .dense(let weight):
        return take(weight, indices, axis: 0)
      case let .affine(weight, scales, biases, settings):
        // Expand only the rows referenced by this step.
        return dequantized(
          weight[indices],
          scales: scales[indices],
          biases: biases[indices],
          groupSize: settings.groupSize,
          bits: settings.bits,
          mode: .affine
        )
      }
    }
  }

  struct Layer {
    let index: Int
    let inputNorm: MLXArray
    let postNorm: MLXArray
    let query: Matrix
    let key: Matrix
    let value: Matrix
    let output: Matrix
    let gate: Matrix
    let up: Matrix
    let down: Matrix
  }

  private let source: [String: MLXArray]
  private let quantization: LlamaQuantization
  private var remainingBytes: Int64
  private(set) var selected: [String: MLXArray] = [:]

  init(source: [String: MLXArray], configuration: Data, budget: Int64) throws {
    self.source = source
    quantization = try LlamaQuantization(configuration: configuration)
    remainingBytes = budget
  }

  mutating func layer(_ index: Int, width: Int, kvWidth: Int, inner: Int) throws -> Layer {
    let prefix = "model.layers.\(index)"
    let attention = "\(prefix).self_attn"
    let mlp = "\(prefix).mlp"
    return try Layer(
      index: index,
      inputNorm: norm("\(prefix).input_layernorm", width),
      postNorm: norm("\(prefix).post_attention_layernorm", width),
      query: matrix("\(attention).q_proj", width, width),
      key: matrix("\(attention).k_proj", kvWidth, width),
      value: matrix("\(attention).v_proj", kvWidth, width),
      output: matrix("\(attention).o_proj", width, width),
      gate: matrix("\(mlp).gate_proj", inner, width),
      up: matrix("\(mlp).up_proj", inner, width),
      down: matrix("\(mlp).down_proj", width, inner)
    )
  }

  mutating func norm(_ name: String, _ width: Int) throws -> MLXArray {
    try validateDense(name)
    return try tensor("\(name).weight", shape: [width])
  }

  mutating func matrix(_ name: String, _ rows: Int, _ columns: Int) throws -> Matrix {
    let key = "\(name).weight"
    guard source[key]?.dtype == .uint32 else {
      try validateDense(name)
      return .dense(try tensor(key, shape: [rows, columns]))
    }
    guard let settings = quantization.settings(for: name),
      columns.isMultiple(of: settings.groupSize),
      source["\(name).bias"] == nil, source["\(name).global_scale"] == nil
    else { throw Invalid("Provide valid MLX affine settings for \(name).") }

    let wordBits = UInt32.bitWidth
    let packed = [rows, columns * settings.bits / wordBits]
    let groups = [rows, columns / settings.groupSize]
    let weight = try tensor(key, shape: packed, packed: true)
    let scales = try tensor("\(name).scales", shape: groups)
    let biases = try tensor("\(name).biases", shape: groups)
    guard scales.dtype == biases.dtype else {
      throw Invalid("Use the same floating precision for \(name).scales and \(name).biases.")
    }
    return .affine(weight, scales, biases, settings)
  }

  private func validateDense(_ name: String) throws {
    let suffixes = ["scales", "biases", "bias", "global_scale"]
    guard suffixes.allSatisfy({ source["\(name).\($0)"] == nil })
    else { throw Invalid("Unexpected bias or quantization data for dense tensor \(name).") }
  }

  private mutating func tensor(_ key: String, shape: [Int], packed: Bool = false) throws -> MLXArray
  {
    guard let value = source[key], value.shape == shape else {
      throw Invalid("Provide \(key) with shape \(shape).")
    }
    if !packed, ![DType.float16, .bfloat16, .float32].contains(value.dtype) {
      throw Invalid("Use FP16, BF16 or FP32 values for \(key).")
    }
    guard selected[key] == nil else { return value }
    guard value.nbytes <= remainingBytes else {
      throw Invalid("This peer cannot fit \(key) in its remaining weight budget.")
    }
    remainingBytes -= Int64(value.nbytes)
    selected[key] = value
    log.debug("cluster.weight_selected bytes=\(value.nbytes, privacy: .public)")
    return value
  }
}
