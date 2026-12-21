//
//  MiMoTensor.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX

/// Converted MiMo V2 uses the same tensor names in safetensors headers and MLX modules.
public struct MiMoTensor {
  let shape: [Int]
  let dtype: DType

  public init(shape: [Int], dtype: DType) {
    self.shape = shape
    self.dtype = dtype
  }

  var isFloating: Bool { [.float16, .bfloat16, .float32].contains(dtype) }

  public struct Attention {
    let queries: Int
    let keys: Int
    let width: Int
    let values: Int
    let hasSink: Bool

    public init(queries: Int, keys: Int, width: Int, values: Int, hasSink: Bool) {
      self.queries = queries
      self.keys = keys
      self.width = width
      self.values = values
      self.hasSink = hasSink
    }
  }

  public struct Dimensions {
    let vocabulary: Int
    let hidden: Int
    let intermediate: Int
    let moeIntermediate: Int

    public init(vocabulary: Int, hidden: Int, intermediate: Int, moeIntermediate: Int) {
      self.vocabulary = vocabulary
      self.hidden = hidden
      self.intermediate = intermediate
      self.moeIntermediate = moeIntermediate
    }
  }

  public struct Layer {
    let attention: Attention
    let experts: Int?

    public init(attention: Attention, experts: Int?) {
      self.attention = attention
      self.experts = experts
    }
  }

  public struct Invalid: Error {
    public let reason: String
  }

  private static func validatePacking(
    _ spec: ExpertQuantization,
    scales: MiMoTensor,
    biases: MiMoTensor?
  ) -> Bool {
    let fourBits = 4
    let minimumBits = 2
    let unsupportedBits = 7
    let maximumBits = 8
    let largeGroup = 128
    switch spec.mode {
    case .mxfp4:
      return spec.bits == fourBits && spec.groupSize == UInt32.bitWidth
        && scales.dtype == .uint8 && biases == nil
    case .affine:
      return (minimumBits...maximumBits).contains(spec.bits) && spec.bits != unsupportedBits
        && [UInt32.bitWidth, UInt64.bitWidth, largeGroup].contains(spec.groupSize)
        && biases?.shape == scales.shape && biases?.dtype == scales.dtype && scales.isFloating
    default:
      return false
    }
  }

  public static func validate(
    _ tensors: [String: MiMoTensor],
    dimensions: Dimensions,
    layers: [Layer],
    streamed: Bool,
    quantization: (String) -> (settings: ExpertQuantization?, required: Bool)
  ) throws {
    var remaining = Set(tensors.keys)

    func tensor(_ path: String, _ expected: [Int]) throws {
      guard let value = tensors[path], value.shape == expected, value.isFloating else {
        throw Invalid(reason: "Missing or invalid MiMo V2 tensor \(path).")
      }
      remaining.remove(path)
    }

    func projection(_ path: String, _ expected: [Int]) throws {
      let name = path + ".weight"
      guard let weight = tensors[name] else {
        throw Invalid(reason: "Missing MiMo V2 tensor \(name).")
      }
      let packing = quantization(path)
      guard let scales = tensors[path + ".scales"] else {
        guard !packing.required else {
          throw Invalid(reason: "Missing MiMo V2 scales for \(path).")
        }
        try tensor(name, expected)
        return
      }
      let prefix = Array(expected.dropLast())
      guard let spec = packing.settings, let input = expected.last, weight.dtype == .uint32,
        validatePacking(spec, scales: scales, biases: tensors[path + ".biases"]),
        input.isMultiple(of: spec.groupSize),
        weight.shape == prefix + [
          try ExpertAllocation.multiply(input / UInt32.bitWidth, spec.bits)
        ],
        scales.shape == prefix + [input / spec.groupSize]
      else {
        throw Invalid(
          reason: "Check the MiMo V2 quantization settings and packed tensors for \(path).")
      }
      remaining.remove(name)
      remaining.remove(path + ".scales")
      remaining.remove(path + ".biases")
    }

    try projection("model.embed_tokens", [dimensions.vocabulary, dimensions.hidden])
    try projection("lm_head", [dimensions.vocabulary, dimensions.hidden])
    try tensor("model.norm.weight", [dimensions.hidden])
    try validateLayers(
      layers,
      dimensions: dimensions,
      streamed: streamed,
      tensor: tensor,
      projection: projection)
    if let raw = remaining.min() {
      throw Invalid(
        reason: "MiMo V2 requires split projections and stacked experts. Replace \(raw).")
    }
  }

  private static func validateLayers(
    _ layers: [Layer],
    dimensions: Dimensions,
    streamed: Bool,
    tensor: (String, [Int]) throws -> Void,
    projection: (String, [Int]) throws -> Void
  ) throws {
    let hiddenSize = dimensions.hidden
    for (index, spec) in layers.enumerated() {
      let heads = spec.attention
      let layer = "model.layers.\(index)"
      let path = layer + ".self_attn."
      try tensor(layer + ".input_layernorm.weight", [hiddenSize])
      try tensor(layer + ".post_attention_layernorm.weight", [hiddenSize])
      if heads.hasSink { try tensor(path + "attention_sink_bias", [heads.queries]) }
      try projection(
        path + "q_proj", [ExpertAllocation.multiply(heads.queries, heads.width), hiddenSize])
      try projection(
        path + "k_proj", [ExpertAllocation.multiply(heads.keys, heads.width), hiddenSize])
      try projection(
        path + "v_proj", [ExpertAllocation.multiply(heads.keys, heads.values), hiddenSize])
      try projection(
        path + "o_proj", [hiddenSize, ExpertAllocation.multiply(heads.queries, heads.values)])
      let mlp = layer + ".mlp."
      let prefix: String
      let batch: [Int]
      let inner: Int
      if let experts = spec.experts {
        try tensor(mlp + "gate.weight", [experts, hiddenSize])
        try tensor(mlp + "gate.e_score_correction_bias", [experts])
        if streamed { continue }
        prefix = mlp + "switch_mlp."
        batch = [experts]
        inner = dimensions.moeIntermediate
      } else {
        prefix = mlp
        batch = []
        inner = dimensions.intermediate
      }
      try projection(prefix + "gate_proj", batch + [inner, hiddenSize])
      try projection(prefix + "up_proj", batch + [inner, hiddenSize])
      try projection(prefix + "down_proj", batch + [hiddenSize, inner])
    }
  }
}
