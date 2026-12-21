//
//  InklingSparseFFN.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

private let gateAndUp = 2
private let groupSize = 16
private let valuesPerByte = 2
private let valuesPerWord = 8
private let matrixRank = 2

struct InklingSparseGeometry {
  let hidden: Int
  let intermediate: Int
  let routed: Int
  let shared: Int
  let topK: Int
  let routeScale: Float
}

// MARK: - InklingSharedFFN

private final class InklingSharedFFN: Module {
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "up_proj") var up: Linear
  @ModuleInfo(key: "down_proj") var down: Linear

  init(_ shape: InklingSparseGeometry) {
    let width = shape.intermediate * shape.shared
    _gate.wrappedValue = Linear(shape.hidden, width, bias: false)
    _up.wrappedValue = Linear(shape.hidden, width, bias: false)
    _down.wrappedValue = Linear(width, shape.hidden, bias: false)
    super.init()
  }

  func callAsFunction(_ input: MLXArray, weights: MLXArray) -> MLXArray {
    down(silu(gate(input)) * up(input) * weights)
  }
}

// MARK: - InklingSparseFFN

/// The original Inkling combines selected routed experts and always-on shared experts.
final class InklingSparseFFN: Module, UnaryLayer {
  @ParameterInfo(key: "gate_weight") private var gate: MLXArray
  @ParameterInfo(key: "e_score_correction_bias") private var correction: MLXArray
  @ParameterInfo(key: "global_scale") private var scale: MLXArray
  @ModuleInfo(key: "switch_mlp") private var routed: Module
  @ModuleInfo(key: "shared_experts") private var shared: InklingSharedFFN
  private let shape: InklingSparseGeometry

  init(_ shape: InklingSparseGeometry) {
    self.shape = shape
    _gate.wrappedValue = MLXArray.zeros([shape.routed + shape.shared, shape.hidden])
    _correction.wrappedValue = MLXArray.zeros([shape.routed])
    _scale.wrappedValue = MLXArray.ones([1])
    _routed.wrappedValue = SwitchGLU(
      inputDims: shape.hidden, hiddenDims: shape.intermediate, numExperts: shape.routed)
    _shared.wrappedValue = InklingSharedFFN(shape)
    super.init()
  }

  /// The loader has exclusive model access until all checkpoint tensors load.
  func usePackedExperts() throws {
    try update(
      modules: .unflattened([("switch_mlp", InklingPackedExperts(shape))]),
      verify: .noUnusedKeys)
  }

  /// Correction affects the selected IDs. The original logits determine weights.
  struct Route {
    let indices: MLXArray
    let routed: MLXArray
    let shared: MLXArray
  }

  func route(_ rows: MLXArray) -> Route {
    let logits = matmul(rows, gate.asType(rows.dtype).transposed()).asType(.float32)
    let candidates = logits[0..., ..<shape.routed]
    let scores = sigmoid(candidates) + correction
    let selected = argPartition(-scores, kth: shape.topK - 1, axis: -1)[0..., ..<shape.topK]
    let selectedLogits = takeAlong(candidates, selected, axis: -1)
    let joint = concatenated([selectedLogits, logits[0..., shape.routed...]], axis: -1)
    let logProbability = -logAddExp(MLXArray(Float(0)), -joint)
    let weights =
      (softmax(logProbability, axis: -1) * shape.routeScale * scale.asType(.float32))
      .asType(rows.dtype)
    return Route(
      indices: selected.asType(.uint32),
      routed: weights[0..., ..<shape.topK],
      shared: weights[0..., shape.topK...]
    )
  }

  func callAsFunction(_ input: MLXArray) -> MLXArray {
    let rows = input.reshaped(-1, shape.hidden)
    let route = route(rows)
    let outputs: MLXArray
    if let packed = routed as? InklingPackedExperts {
      outputs = packed(rows, route.indices)
    } else {
      let floating = routed as? SwitchGLU
      precondition(floating != nil, "Inkling experts require a supported projection module.")
      outputs = floating.unsafelyUnwrapped(rows, route.indices)
    }
    let routedOutput = weightedExpertSum(outputs, route.routed)
    let sharedWeights = repeated(route.shared, count: shape.intermediate, axis: -1)
    let sharedOutput = shared(rows, weights: sharedWeights)
    return (routedOutput + sharedOutput).reshaped(input.shape).asType(input.dtype)
  }
}

// MARK: - InklingExpertCheckpoint

/// Convert original split expert tensors to the MLX module paths.
enum InklingExpertCheckpoint {
  static func remap(
    _ original: ModelCheckpoint,
    layer: Int,
    shape: InklingSparseGeometry,
    modelOpt: Bool = false
  ) throws -> ModelCheckpoint {
    let source = "model.llm.layers.\(layer).mlp."
    let target = "model.layers.\(layer).mlp."
    let raw = original.weights.keys.filter { $0.hasPrefix(source) }
    guard !raw.isEmpty else { return original }
    var mapping = Mapping(
      source: source, target: target, shape: shape, modelOpt: modelOpt, result: original)
    return try mapping.load(raw)
  }

  private struct Mapping {
    let source: String
    let target: String
    let shape: InklingSparseGeometry
    let modelOpt: Bool
    var result: ModelCheckpoint

    let floating: [DType] = [.float16, .bfloat16, .float32]

    mutating func read(
      _ name: String, shape: [Int], precision: [DType] = [.float16, .bfloat16, .float32]
    )
      throws -> MLXArray
    {
      let key = source + name
      guard let value = result.weights.removeValue(forKey: key), value.shape == shape,
        precision.contains(value.dtype)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Expected Inkling expert tensor \(key) with shape \(shape) and precision \(precision)."
        )
      }
      return value
    }

    mutating func scale2(for projection: String) throws -> MLXArray {
      let key = source + "experts.\(projection).scale2"
      guard let value = result.weights.removeValue(forKey: key),
        value.shape.first == shape.routed, value.shape.dropFirst().allSatisfy({ $0 == 1 }),
        floating.contains(value.dtype)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Expected one Inkling NVFP4 expert scale at \(key).")
      }
      let scales = value.asType(.float32).reshaped(shape.routed)
      guard logicalAnd(isFinite(scales), scales .> 0).all().item(Bool.self) else {
        throw ModelFactoryError.invalidConfiguration(
          "Inkling NVFP4 expert scales must be finite and positive at \(key).")
      }
      return scales
    }

    mutating func write(_ name: String, _ value: MLXArray) throws {
      let key = target + name
      guard result.weights[key] == nil else {
        throw ModelFactoryError.invalidConfiguration(
          "Duplicate Inkling expert tensor \(key).")
      }
      result.weights[key] = value
    }
    func projections(_ input: MLXArray, experts: Int, columns: Int) -> (MLXArray, MLXArray) {
      let pair = input.reshaped(experts, shape.intermediate, gateAndUp, columns)
      return (
        contiguous(pair[0..., 0..., 0, 0...]),
        contiguous(pair[0..., 0..., 1, 0...])
      )
    }

    mutating func loadRouter() throws {
      try write(
        "gate_weight", read("gate.weight", shape: [shape.routed + shape.shared, shape.hidden]))
      try write("e_score_correction_bias", read("gate.bias", shape: [shape.routed]))
      let scale =
        result.weights[source + "gate.global_scale"] != nil
        ? "gate.global_scale" : "global_scale"
      try write("global_scale", read(scale, shape: [1]))

    }

    mutating func loadExperts() throws {
      if result.weights[source + "experts.w13_weight"]?.dtype == .uint8 {
        guard modelOpt, shape.hidden.isMultiple(of: groupSize),
          shape.intermediate.isMultiple(of: groupSize)
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Check the raw Inkling ModelOpt NVFP4 metadata and block dimensions.")
        }
        let w13 = try read(
          "experts.w13_weight",
          shape: [shape.routed, gateAndUp * shape.intermediate, shape.hidden / valuesPerByte],
          precision: [.uint8]
        )
        let w2 = try read(
          "experts.w2_weight",
          shape: [shape.routed, shape.hidden, shape.intermediate / valuesPerByte],
          precision: [.uint8])
        let s13 = try read(
          "experts.w13_weight.scale",
          shape: [shape.routed, gateAndUp * shape.intermediate, shape.hidden / groupSize],
          precision: [.uint8])
        let s2 = try read(
          "experts.w2_weight.scale",
          shape: [shape.routed, shape.hidden, shape.intermediate / groupSize],
          precision: [.uint8])
        let (gate, up) = projections(
          w13.view(dtype: .uint32), experts: shape.routed, columns: shape.hidden / valuesPerWord)
        let (gateScales, upScales) = projections(
          s13, experts: shape.routed, columns: shape.hidden / groupSize)
        try write("switch_mlp.gate_proj.weight", gate)
        try write("switch_mlp.gate_proj.scales", gateScales)
        try write("switch_mlp.up_proj.weight", up)
        try write("switch_mlp.up_proj.scales", upScales)
        try write("switch_mlp.down_proj.weight", w2.view(dtype: .uint32))
        try write("switch_mlp.down_proj.scales", s2)
        let gateScale = try scale2(for: "w13_weight")
        let outputScale = try gateScale * scale2(for: "w2_weight")
        guard isFinite(outputScale).all().item(Bool.self) else {
          throw ModelFactoryError.invalidConfiguration(
            "Combined Inkling NVFP4 expert scales exceed Float32.")
        }
        try write("switch_mlp.gate_scale", gateScale)
        try write("switch_mlp.out_scale", outputScale)
      } else {
        let w13 = try read(
          "experts.w13_weight", shape: [shape.routed, gateAndUp * shape.intermediate, shape.hidden])
        let w2 = try read(
          "experts.w2_weight", shape: [shape.routed, shape.hidden, shape.intermediate])
        let (gate, up) = projections(w13, experts: shape.routed, columns: shape.hidden)
        try write("switch_mlp.gate_proj.weight", gate)
        try write("switch_mlp.up_proj.weight", up)
        try write("switch_mlp.down_proj.weight", w2)
      }

    }

    mutating func loadShared() throws {
      let sharedWidth = shape.shared * shape.intermediate
      let sharedKey = "shared_experts.shared_w13_weight"
      let sharedShape =
        result.weights[source + sharedKey]?.ndim == matrixRank
        ? [gateAndUp * sharedWidth, shape.hidden]
        : [shape.shared, gateAndUp * shape.intermediate, shape.hidden]
      let sharedW13 = try read(sharedKey, shape: sharedShape)
      let downKey = "shared_experts.shared_w2_weight"
      let downShape =
        result.weights[source + downKey]?.ndim == matrixRank
        ? [shape.hidden, sharedWidth] : [shape.shared, shape.hidden, shape.intermediate]
      let sharedW2 = try read(downKey, shape: downShape)
      let (sharedGate, sharedUp) = projections(
        sharedW13, experts: shape.shared, columns: shape.hidden)
      try write("shared_experts.gate_proj.weight", sharedGate.reshaped(sharedWidth, shape.hidden))
      try write("shared_experts.up_proj.weight", sharedUp.reshaped(sharedWidth, shape.hidden))
      let down =
        sharedW2.ndim == matrixRank
        ? sharedW2 : sharedW2.transposed(1, 0, gateAndUp).reshaped(shape.hidden, sharedWidth)
      try write("shared_experts.down_proj.weight", contiguous(down))

    }

    mutating func load(_ raw: [String]) throws -> ModelCheckpoint {
      try loadRouter()
      try loadExperts()
      try loadShared()
      for weight in ["w13_weight", "w2_weight"] {
        for sidecar in ["input_amax", "original_shape"] {
          result.weights.removeValue(forKey: source + "experts.\(weight).\(sidecar)")
        }
      }
      if let unexpected = raw.sorted().first(where: { result.weights[$0] != nil }) {
        throw ModelFactoryError.invalidConfiguration(
          "Unsupported Inkling expert tensor \(unexpected).")
      }
      return result
    }
  }
}
