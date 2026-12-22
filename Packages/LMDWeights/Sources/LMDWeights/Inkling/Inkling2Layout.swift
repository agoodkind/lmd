//
//  Inkling2Layout.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX

public protocol InklingLoop {
  var gateRank: Int { get }
  var core: Range<Int> { get }
}

// MARK: - InklingDimensions

public protocol InklingDimensions {
  associatedtype Loop: InklingLoop

  var loop: Loop? { get }
  var hiddenLayers: Int { get }
  var hiddenSize: Int { get }
  var localLayerIds: [Int] { get }
  var attentionHeads: Int { get }
  var slidingAttentionHeads: Int { get }
  var kvHeads: Int { get }
  var slidingKVHeads: Int { get }
  var headDim: Int { get }
  var slidingHeadDim: Int { get }
  var relativeDim: Int { get }
  var convolutionKernelSize: Int { get }
  var experts: Int { get }
  var intermediateSize: Int { get }
}

// MARK: - InklingQuantization

public protocol InklingQuantization {
  associatedtype Option
  associatedtype Quantization: Equatable

  var perLayerQuantization: [String: Option] { get set }

  func quantization(layer: String) -> Quantization?
}

// MARK: - InklingLayoutError

public enum InklingLayoutError: Error {
  case collision(String, String)
  case invalidConfiguration(String)
}

// MARK: - Inkling2Layout

public struct Inkling2Layout<Settings: InklingQuantization> {
  public private(set) var weights: [String: MLXArray]
  public private(set) var settings: Settings?
  public private(set) var origins = [String: String]()

  public init(weights: [String: MLXArray], settings: Settings?) {
    self.weights = weights
    self.settings = settings
  }

  private var gates: [String] { ["q", "k", "v", "mlp"] }

  private mutating func insert(_ value: MLXArray, at name: String, from origin: String) throws {
    guard weights[name] == nil else {
      throw InklingLayoutError.collision(origin, name)
    }
    weights[name] = value
    origins[name] = origin
  }

  private mutating func take(_ name: String, shape: [Int]) throws -> MLXArray {
    guard let value = weights.removeValue(forKey: name), value.shape == shape else {
      throw InklingLayoutError.invalidConfiguration("Inkling 2 needs \(name) with shape \(shape).")
    }
    return value
  }

  public mutating func unpack(_ text: some InklingDimensions) throws {
    let matrixRank = 2
    for (name, value) in weights {
      if name.hasSuffix(".conv1d.weight"), value.ndim == matrixRank {
        weights[name] = value.expandedDimensions(axis: matrixRank)
      } else if name.hasSuffix("_input.query"), value.shape == [1, text.hiddenSize] {
        weights[name] = value[0]
      }
    }
    var queries = [MLXArray]()
    for layer in 0..<text.hiddenLayers {
      let path = "language_model.layers.\(layer)"
      let sliding = text.localLayerIds.contains(layer)
      let heads = sliding ? text.slidingAttentionHeads : text.attentionHeads
      let kv = sliding ? text.slidingKVHeads : text.kvHeads
      let width = sliding ? text.slidingHeadDim : text.headDim
      let queryWidth = heads * width
      let suffix = [
        ("r_proj", heads * text.relativeDim), ("gate_proj", queryWidth), ("sink_proj", heads),
      ]
      let attention = "\(path).self_attn"
      if sliding {
        let first = [("q_proj", queryWidth), ("k_proj", kv * width), ("v_proj", kv * width)]
        try split(attention, "in_proj", first + suffix)
      } else {
        try split(attention, "q_proj", [("q_proj", queryWidth)] + suffix)
        for axis in ["k", "v"] {
          try split(
            attention,
            "\(axis)_proj",
            [
              ("\(axis)_proj", kv * width),
              ("\(axis)_sconv.weight_proj", kv * text.convolutionKernelSize),
            ])
        }
      }
      if let loop = text.loop, loop.core.contains(layer) {
        queries.append(
          try take("\(path).loop_message.query", shape: [gates.count, text.hiddenSize]))
        if weights["\(path).loop_down"] != nil || weights["\(path).loop_gain_forget"] != nil {
          try controllers(path, width: text.hiddenSize, rank: loop.gateRank)
        }
      }
    }
    if let first = text.loop?.core.first {
      try insert(
        stacked(queries),
        at: "language_model.message_input.query",
        from: "language_model.layers.\(first).loop_message.query")
    }
  }

  /// Each row of a packed weight shares its range with the corresponding scales and biases.
  private mutating func split(_ path: String, _ input: String, _ parts: [(String, Int)]) throws {
    let matrixRank = 2
    let module = "\(path).\(input)"
    let rows = parts.reduce(0) { $0 + $1.1 }
    let option = settings?.perLayerQuantization.removeValue(forKey: module)
    for suffix in ["weight", "scales", "biases"] {
      let name = "\(module).\(suffix)"
      guard let value = weights.removeValue(forKey: name) else {
        if suffix != "weight" { continue }
        throw InklingLayoutError.invalidConfiguration("Missing Inkling 2 tensor \(name).")
      }
      guard value.ndim == matrixRank, value.dim(0) == rows else {
        throw InklingLayoutError.invalidConfiguration("Inkling 2 needs \(rows) rows in \(name).")
      }
      var first = 0
      for (part, count) in parts {
        let target = "\(path).\(part)"
        try insert(
          value[first..<first + count],
          at: "\(target).\(suffix)",
          from: name)
        if suffix == "weight", let option {
          settings?.perLayerQuantization[target] = option
        }
        first += count
      }
    }
  }

  private mutating func controllers(_ path: String, width: Int, rank: Int) throws {
    let pairSize = 2
    let down = try take("\(path).loop_down", shape: [gates.count, pairSize, width, rank])
    let pair = try take("\(path).loop_gain_forget", shape: [gates.count, rank, pairSize * width])
    for (index, gate) in gates.enumerated() {
      let prefix = "\(path).\(gate)_message_gate"
      try insert(
        down[index].reshaped(pairSize * width, rank).T.contiguous(),
        at: "\(prefix).down_proj.weight",
        from: "\(path).loop_down")
      for (part, label) in ["message", "forget"].enumerated() {
        let rows = (part * width)..<((part + 1) * width)
        try insert(
          pair[index, 0..., rows].T.contiguous(),
          at: "\(prefix).\(label)_gate_proj.weight",
          from: "\(path).loop_gain_forget")
      }
    }
  }

  private var scaleFactor: Float {
    let fp4Maximum: Float = 6
    let fp8Maximum: Float = 448
    return fp4Maximum * fp8Maximum
  }

  public mutating func joinExperts(_ text: some InklingDimensions, float32Suffixes: [String]) throws
  {
    let matrixRank = 2
    let expertRank = 3
    for (name, value) in weights where float32Suffixes.contains(where: name.hasSuffix) {
      weights[name] = value.asType(.float32)
    }
    for layer in 0..<text.hiddenLayers {
      let path = "language_model.layers.\(layer).mlp.experts"
      let gate = "\(path).gate_proj"
      let up = "\(path).up_proj"
      let fused = "\(path).gate_up_proj"
      let down = "\(path).down_proj"
      guard settings?.quantization(layer: gate) == settings?.quantization(layer: up) else {
        throw InklingLayoutError.invalidConfiguration(
          "Use matching gate and up quantization for \(path).")
      }
      let option = settings?.perLayerQuantization.removeValue(forKey: gate)
      settings?.perLayerQuantization[up] = nil
      settings?.perLayerQuantization[fused] = option
      for suffix in ["weight", "scales", "biases"] {
        let left = weights.removeValue(forKey: "\(gate).\(suffix)")
        let right = weights.removeValue(forKey: "\(up).\(suffix)")
        if suffix == "biases", left == nil, right == nil { continue }
        guard let left, let right, left.ndim == expertRank, right.shape == left.shape,
          left.dtype == right.dtype, left.dim(0) == text.experts,
          left.dim(1) == text.intermediateSize
        else {
          throw InklingLayoutError.invalidConfiguration(
            "Check both gate and up \(suffix) tensors for \(path).")
        }
        let joined = stacked([left, right], axis: matrixRank).reshaped(
          text.experts, text.intermediateSize + text.intermediateSize, left.dim(matrixRank))
        try insert(
          joined,
          at: "\(fused).\(suffix)",
          from: "\(gate).\(suffix)")
      }
      // mlx-lm divides amax by the product of the FP4 and FP8 maxima.
      for suffix in ["weight_scale_2", "global_scale"] {
        let factor: Float = suffix == "weight_scale_2" ? scaleFactor : 1
        if weights["\(gate).\(suffix)"] != nil || weights["\(up).\(suffix)"] != nil {
          let left = try take("\(gate).\(suffix)", shape: [text.experts])
          let right = try take("\(up).\(suffix)", shape: [text.experts])
          guard arrayEqual(left, right).item(Bool.self) else {
            throw InklingLayoutError.invalidConfiguration(
              "Use equal gate and up expert scales for \(path).")
          }
          try insert(
            left.asType(.float32) * factor,
            at: "\(fused).global_scale",
            from: "\(gate).\(suffix)")
        }
      }
      if weights["\(down).weight_scale_2"] != nil {
        let scale = try take("\(down).weight_scale_2", shape: [text.experts])
        try insert(
          scale.asType(.float32) * scaleFactor,
          at: "\(down).global_scale",
          from: "\(down).weight_scale_2")
      }
    }
  }
}
