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
import MLXLLM
import MLXNN
import SwiftLMCore

private let log = AppLogger.logger(category: "LlamaPartitionWeights")

struct LlamaPartitionWeights {
  typealias Invalid = LlamaPartition.InvalidInput

  struct Affine {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let settings: LlamaQuantization.Affine
  }

  enum Matrix {
    case affine(Affine, bias: MLXArray?)
    case dense(MLXArray, bias: MLXArray?)

    func callAsFunction(_ input: MLXArray) -> MLXArray {
      switch self {
      case let .dense(weight, bias):
        if let bias { return addMM(bias, input, weight.T) }
        return matmul(input, weight.T)
      case let .affine(matrix, bias):
        let result = quantizedMM(
          input,
          matrix.weight,
          scales: matrix.scales,
          biases: matrix.biases,
          transpose: true,
          groupSize: matrix.settings.groupSize,
          bits: matrix.settings.bits,
          mode: .affine
        )
        if let bias { return result + bias }
        return result
      }
    }

    func rows(_ indices: MLXArray) -> MLXArray {
      switch self {
      case .dense(let weight, _):
        return take(weight, indices, axis: 0)
      case .affine(let matrix, _):
        // Expand only the rows referenced by this step.
        return dequantized(
          matrix.weight[indices],
          scales: matrix.scales[indices],
          biases: matrix.biases[indices],
          groupSize: matrix.settings.groupSize,
          bits: matrix.settings.bits,
          mode: .affine
        )
      }
    }
  }

  struct Layer {
    let index: Int
    let inputNorm: MLXArray
    let postNorm: MLXArray
    let queryNorm: MLXArray?
    let keyNorm: MLXArray?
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
  private let architecture: PartitionArchitecture
  private(set) var remainingBytes: Int64
  private(set) var selected: [String: MLXArray] = [:]

  init(
    source: [String: MLXArray],
    configuration: Data,
    architecture: PartitionArchitecture,
    budget: Int64
  ) throws {
    self.source = source
    self.architecture = architecture
    quantization = try LlamaQuantization(configuration: configuration)
    remainingBytes = budget
  }

  mutating func layer(_ index: Int, config: LlamaPartition.Configuration) throws -> Layer {
    let width = config.hiddenSize
    let kvWidth = config.numKeyValueHeads * config.headWidth
    let inner = config.intermediateSize
    let prefix = "model.layers.\(index)"
    let attention = "\(prefix).self_attn"
    let mlp = "\(prefix).mlp"
    return try Layer(
      index: index,
      inputNorm: norm("\(prefix).input_layernorm", width),
      postNorm: norm("\(prefix).post_attention_layernorm", width),
      queryNorm: architecture == .qwen3 ? norm("\(attention).q_norm", config.headWidth) : nil,
      keyNorm: architecture == .qwen3 ? norm("\(attention).k_norm", config.headWidth) : nil,
      query: matrix("\(attention).q_proj", config.queryWidth, width),
      key: matrix("\(attention).k_proj", kvWidth, width),
      value: matrix("\(attention).v_proj", kvWidth, width),
      output: matrix("\(attention).o_proj", width, config.queryWidth),
      gate: matrix("\(mlp).gate_proj", inner, width),
      up: matrix("\(mlp).up_proj", inner, width),
      down: matrix("\(mlp).down_proj", width, inner)
    )
  }

  mutating func norm(_ name: String, _ width: Int) throws -> MLXArray {
    try validateDense(name)
    guard source[name + ".bias"] == nil else { throw Invalid("Unexpected bias for \(name).") }
    return try tensor("\(name).weight", shape: [width])
  }

  mutating func matrix(_ name: String, _ rows: Int, _ columns: Int) throws -> Matrix {
    let key = "\(name).weight"
    let bias: MLXArray?
    if architecture.requiresBias(for: name) {
      bias = try tensor(name + ".bias", shape: [rows])
    } else {
      guard source[name + ".bias"] == nil else { throw Invalid("Unexpected bias for \(name).") }
      bias = nil
    }
    guard source[key]?.dtype == .uint32 else {
      try validateDense(name)
      return .dense(try tensor(key, shape: [rows, columns]), bias: bias)
    }
    guard let settings = quantization.settings(for: name),
      columns.isMultiple(of: settings.groupSize),
      source["\(name).global_scale"] == nil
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
    let matrix = Affine(weight: weight, scales: scales, biases: biases, settings: settings)
    return .affine(matrix, bias: bias)
  }

  private func validateDense(_ name: String) throws {
    let suffixes = ["scales", "biases", "global_scale"]
    guard suffixes.allSatisfy({ source["\(name).\($0)"] == nil })
    else { throw Invalid("Unexpected quantization data for dense tensor \(name).") }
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

// MARK: - LlamaPartitionWeights

extension LlamaPartitionWeights {
  /// Check every convolution before the model library changes its axis order.
  static func prepareHybrid(_ weights: [String: MLXArray], tied: Bool) throws -> [String: MLXArray]
  {
    let suffix = ".linear_attn.conv1d.weight"
    let shapes = weights.filter { $0.key.hasSuffix(suffix) }.mapValues(\.shape)
    let rank = 3
    for (name, shape) in shapes {
      guard shape.count == rank, shape.dropFirst().count(where: { $0 == 1 }) == 1 else {
        throw Invalid("Invalid convolution shape for \(name).")
      }
    }
    guard Set(shapes.values.map { $0[1] == 1 }).count <= 1 else {
      throw Invalid("Mixed Qwen3.5 convolution layouts.")
    }
    return try Qwen35PartitionBlock.prepareWeights(weights, tied: tied)
  }

  mutating func hybridLayer(
    _ index: Int, metadata: Qwen35PartitionConfiguration, text: Qwen35TextConfiguration
  ) throws -> Qwen35PartitionBlock {
    let prefix = "model.layers.\(index)."
    let shapes = try metadata.layerShapes(index)
    var values: [String: MLXArray] = [:]
    var replacements: [(String, Module)] = []
    for (key, shape) in shapes {
      let path = prefix + key
      let matrixRank = 2
      if shape.count == matrixRank, key.hasSuffix(".weight") {
        let name = String(key.dropLast(".weight".count))
        switch try matrix(prefix + name, shape[0], shape[1]) {
        case .dense(let weight, _):
          values[key] = weight
        case .affine(let packed, _):
          values[key] = packed.weight
          values[name + ".scales"] = packed.scales
          values[name + ".biases"] = packed.biases
          replacements.append((name, packed.linear()))
        }
      } else {
        if key.hasSuffix(".weight") {
          let name = String(path.dropLast(".weight".count))
          try validateDense(name)
          guard source[name + ".bias"] == nil else { throw Invalid("Unexpected Qwen3.5 bias.") }
        }
        values[key] = try tensor(path, shape: shape)
      }
    }
    // Validate the assigned weights and budget before constructing the layer.
    let block = Qwen35PartitionBlock(text, index: index)
    if !replacements.isEmpty {
      let modules = ModuleChildren.unflattened(replacements)
      try block.module.update(modules: modules, verify: .noUnusedKeys)
    }
    try block.module.update(parameters: ModuleParameters.unflattened(values), verify: .all)
    try block.prepare()
    return block
  }
}

// MARK: - LlamaPartitionWeights.Affine

extension LlamaPartitionWeights.Affine {
  func linear() -> QuantizedLinear {
    QuantizedLinear(
      weight: weight,
      scales: scales,
      biases: biases,
      groupSize: settings.groupSize,
      bits: settings.bits)
  }
}
