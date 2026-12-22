//
//  ExpertPlan.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import LMDGGUF
import MLX

protocol ExpertTensorMetadata {
  var shape: [Int] { get }
  var dtype: DType { get }
  var isFloating: Bool { get }
}

// MARK: - ExpertTensor

extension ExpertTensor: ExpertTensorMetadata {
  var isFloating: Bool { dtype.isFloatingPoint }
}

// MARK: - ExpertQuantization

public struct ExpertQuantization {
  let groupSize: Int
  let bits: Int
  let mode: QuantizationMode

  public init(groupSize: Int, bits: Int, mode: QuantizationMode) {
    self.groupSize = groupSize
    self.bits = bits
    self.mode = mode
  }

  var isAffineOrMXFP4: Bool { mode == .affine || mode == .mxfp4 }

  func supports(input: Int) -> Bool {
    let minimumBits = 2
    return groupSize > 0 && input.isMultiple(of: groupSize)
      && (minimumBits...UInt8.bitWidth).contains(bits)
  }

  func accepts<Tensor: ExpertTensorMetadata>(scales: Tensor, biases: Tensor?) -> Bool {
    let largestGroup = 128
    let unsupportedBits = 7
    let compactBits = 4
    switch mode {
    case .affine:
      return [UInt32.bitWidth, UInt64.bitWidth, largestGroup].contains(groupSize)
        && bits != unsupportedBits && scales.isFloating && biases?.dtype == scales.dtype
        && biases?.shape == scales.shape
    case .mxfp4, .mxfp8, .nvfp4:
      return biases == nil && scales.dtype == .uint8
        && bits == (mode == .mxfp8 ? UInt8.bitWidth : compactBits)
        && groupSize == (mode == .nvfp4 ? UInt16.bitWidth : UInt32.bitWidth)
    @unknown default:
      return false
    }
  }
}

// MARK: - ExpertProjection

struct ExpertProjection {
  let weight: ExpertTensor
  let scales: ExpertTensor?
  let biases: ExpertTensor?
  let quantization: ExpertQuantization?

  init(
    _ path: String,
    input: Int,
    output: Int,
    tensors: inout [String: ExpertTensor],
    settings: (String) -> ExpertQuantization?
  ) throws {
    guard let matrix = tensors.removeValue(forKey: path + ".weight") else {
      throw ExpertCheckpointError.invalid("Missing stacked projection \(path).")
    }
    weight = matrix
    self.scales = tensors.removeValue(forKey: path + ".scales")
    self.biases = tensors.removeValue(forKey: path + ".biases")
    if weight.isFloating {
      guard weight.shape == [output, input], scales == nil, biases == nil else {
        throw ExpertCheckpointError.invalid("Check floating-point projection \(path).")
      }
      quantization = nil
      return
    }
    guard let config = settings(path), weight.dtype == .uint32, let scales,
      config.supports(input: input)
    else { throw ExpertCheckpointError.invalid("Check quantization settings for \(path).") }
    let packed = try ExpertAllocation.multiply(input, config.bits)
    guard packed.isMultiple(of: UInt32.bitWidth),
      weight.shape == [output, packed / UInt32.bitWidth],
      scales.shape == [output, input / config.groupSize]
    else {
      throw ExpertCheckpointError.invalid("Check packed weight and scale dimensions for \(path).")
    }
    guard config.accepts(scales: scales, biases: biases) else {
      throw ExpertCheckpointError.invalid("Unsupported quantization for \(path).")
    }
    quantization = config
  }
}

// MARK: - ExpertPlan

public struct ExpertPlan {
  struct Layer {
    let index: Int
    let gate: ExpertProjection
    let up: ExpertProjection
    let down: ExpertProjection
  }

  let layers: [Layer]
  let hidden: Int
  let experts: Int
  let topK: Int
  let namespaces: [String]
  public let reservation: ExpertReservation

  public init(
    layerPrefix: String,
    block: String,
    indices: [Int],
    hidden: Int,
    intermediate: Int,
    experts: Int,
    topK: Int,
    tensors: [String: ExpertTensor],
    restrictPacking: Bool,
    settings: (String) -> ExpertQuantization?
  ) throws {
    var remaining = tensors
    var layout = [Layer]()
    var paths = [String]()
    var cache = 0
    var streamed = 0
    var maximumRead = 0
    let page = Int(getpagesize())
    for layer in indices {
      let key = "\(layerPrefix).\(layer).\(block).switch_mlp"
      paths.append(key)
      func projection(_ name: String, _ input: Int, _ output: Int) throws -> ExpertProjection {
        try ExpertProjection(
          key + "." + name,
          input: input,
          output: output,
          tensors: &remaining,
          settings: settings)
      }
      let gate = try projection("gate_proj", hidden, intermediate)
      let up = try projection("up_proj", hidden, intermediate)
      let down = try projection("down_proj", intermediate, hidden)
      var allocation = 0
      for matrix in [gate, up, down] {
        if restrictPacking, let spec = matrix.quantization, !spec.isAffineOrMXFP4 {
          throw ExpertCheckpointError.invalid("Use MXFP4 or affine packing for \(key).")
        }
        let arrays = [matrix.weight, matrix.scales, matrix.biases]
        for tensor in arrays.compactMap(\.self) {
          maximumRead = max(maximumRead, tensor.bytes)
          let total = try ExpertAllocation.multiply(tensor.bytes, experts)
          streamed = try ExpertAllocation.add(streamed, total)
          let buffer = try ExpertAllocation.residentBufferBytes(tensor.bytes, page: page)
          allocation = try ExpertAllocation.add(allocation, buffer)
        }
      }
      layout.append(Layer(index: layer, gate: gate, up: up, down: down))
      cache = try ExpertAllocation.add(cache, ExpertAllocation.multiply(allocation, topK))
    }
    guard remaining.isEmpty else {
      throw ExpertCheckpointError.invalid("Unexpected expert tensors: \(remaining.keys.sorted()).")
    }
    self.hidden = hidden
    self.experts = experts
    self.topK = topK
    layers = layout
    namespaces = paths
    reservation = try ExpertReservation(
      streamed: streamed,
      cache: cache,
      readSize: maximumRead,
      hidden: hidden,
      intermediate: intermediate,
      topK: topK)
  }
}

// MARK: - ExpertReservation

extension ExpertReservation {
  init(
    streamed: Int,
    cache: Int,
    readSize: Int,
    hidden: Int,
    intermediate: Int,
    topK: Int
  ) throws {
    let matrices = 3
    let routes = try ExpertAllocation.multiply(Self.chunkTokens, topK)
    let elements = try ExpertAllocation.multiply(
      ExpertAllocation.add(hidden, intermediate), matrices)
    let activation = try ExpertAllocation.multiply(
      ExpertAllocation.multiply(routes, elements),
      MemoryLayout<Float>.size)
    let workspace = try ExpertAllocation.add(readSize, activation)
    self.init(
      streamedBytes: Int64(streamed),
      cacheLimitBytes: Int64(cache),
      workspaceBytes: Int64(workspace))
  }
}
