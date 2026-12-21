//
//  KimiK3MoE.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

struct KimiK3SiTU: Sendable {
  let beta: Float
  let linearBeta: Float?

  func callAsFunction(_ input: MLXArray, _ up: MLXArray) -> MLXArray {
    let gate = input.asType(.float32)
    let value = up.asType(.float32)
    let bounded = linearBeta.map { $0 * tanh(value / $0) } ?? value
    return ((beta * tanh(gate / beta)) * sigmoid(gate) * bounded).asType(up.dtype)
  }
}

// MARK: - KimiK3MoE

final class KimiK3MoE: Module {
  let layout: KimiK3ExpertConfiguration.Layout
  let expertWidth: Int
  @ModuleInfo var gate: Linear
  @ParameterInfo(key: "e_score_correction_bias") var correctionBias: MLXArray
  @ModuleInfo(key: "switch_mlp") var routed: SwitchGLU
  @ModuleInfo(key: "routed_expert_down_proj") var down: Linear?
  @ModuleInfo(key: "routed_expert_up_proj") var up: Linear?
  @ModuleInfo(key: "routed_expert_norm") var norm: RMSNorm?
  @ModuleInfo(key: "shared_experts") var shared: KimiK3DenseMLP?

  init(_ config: KimiK3TextConfiguration, layout: KimiK3ExpertConfiguration.Layout) {
    self.layout = layout
    let width = layout.latentWidth ?? config.hidden
    expertWidth = width
    _gate.wrappedValue = Linear(config.hidden, layout.count, bias: false)
    _correctionBias.wrappedValue = MLXArray.zeros([layout.count], dtype: .float32)
    let activation = KimiK3SiTU(
      beta: config.activationBeta, linearBeta: config.activationLinearBeta)
    _routed.wrappedValue = SwitchGLU(
      inputDims: width,
      hiddenDims: layout.intermediate,
      numExperts: layout.count,
      activation: MLXNN.silu
    ) { gate, up in activation(gate, up) }
    if let latent = layout.latentWidth {
      _down.wrappedValue = Linear(config.hidden, latent, bias: false)
      _up.wrappedValue = Linear(latent, config.hidden, bias: false)
      if layout.useLatentNorm {
        _norm.wrappedValue = RMSNorm(dimensions: latent, eps: config.epsilon)
      }
    }
    if layout.sharedWidth > 0 {
      _shared.wrappedValue = KimiK3DenseMLP(config, intermediate: layout.sharedWidth)
    }
    super.init()
  }

  func route(logits: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
    let scores = sigmoid(logits.asType(.float32))
    let corrected = scores + correctionBias.asType(.float32)
    let candidates = retainGroups(corrected)
    let indices = stopGradient(
      argPartition(-candidates, kth: layout.perToken - 1, axis: -1)[.ellipsis, 0..<layout.perToken])
    var weights = takeAlong(scores, indices, axis: -1)
    if layout.perToken > 1, layout.renormalize {
      weights /= (weights.sum(axis: -1, keepDims: true) + KimiK3Dimensions.routingEpsilon)
    }
    return (indices, (weights * layout.scaling).asType(logits.dtype))
  }

  private func retainGroups(_ scores: MLXArray) -> MLXArray {
    let dropped = layout.groupCount - layout.selectedGroups
    guard dropped > 0 else { return scores }
    let perGroup = layout.count / layout.groupCount
    let grouped = scores.reshaped(scores.dim(0), scores.dim(1), layout.groupCount, perGroup)
    let groupScore = top(grouped, k: KimiK3Dimensions.groupTopK, axis: -1).sum(
      axis: -1, keepDims: true)
    let toDrop = argPartition(groupScore, kth: dropped - 1, axis: KimiK3Dimensions.penultimateAxis)[
      .ellipsis, 0..<dropped, 0...]
    let indices = broadcast(
      stopGradient(toDrop), to: [scores.dim(0), scores.dim(1), dropped, perGroup])
    let retained = putAlong(
      grouped, indices, values: MLXArray(Float.zero), axis: KimiK3Dimensions.penultimateAxis)
    return flattened(retained, start: KimiK3Dimensions.penultimateAxis, end: -1)
  }

  func callAsFunction(_ input: MLXArray) -> MLXArray {
    let route = route(logits: gate(input))
    let expertInput = down.map { $0(input) } ?? input
    let activated = routed(expertInput, route.indices)
    let combined = (activated * expandedDimensions(route.weights, axis: -1)).sum(
      axis: KimiK3Dimensions.penultimateAxis)
    let normalized = norm.map { $0(combined) } ?? combined
    let restored = up.map { $0(normalized) } ?? normalized
    return shared.map { restored + $0(input) } ?? restored
  }

  func checkpointWeights(_ source: [String: MLXArray]) throws -> [String: MLXArray] {
    var weights = source
    for (original, canonical, shape) in [
      ("w1", "gate_proj", [layout.intermediate, expertWidth]),
      ("w2", "down_proj", [expertWidth, layout.intermediate]),
      ("w3", "up_proj", [layout.intermediate, expertWidth]),
    ] {
      let name = "switch_mlp.\(canonical).weight"
      if let packed = weights[name] {
        guard packed.ndim == KimiK3Dimensions.tensorRank, packed.dim(0) == layout.count,
          packed.dim(1) == shape[0],
          (packed.dtype.isFloatingPoint && packed.shape == [layout.count] + shape)
            || packed.dtype == .uint32
        else { throw invalidWeight(name) }
        continue
      }
      let shards = try (0..<layout.count).map { index in
        let key = "experts.\(index).\(original).weight"
        guard let tensor = weights.removeValue(forKey: key),
          tensor.ndim == KimiK3Dimensions.matrixRank,
          tensor.dim(0) == shape[0],
          (tensor.dtype.isFloatingPoint && tensor.shape == shape) || tensor.dtype == .uint32
        else { throw invalidWeight(key) }
        return tensor
      }
      guard shards.allSatisfy({ $0.dtype == shards[0].dtype && $0.shape == shards[0].shape })
      else { throw invalidWeight(name) }
      weights[name] = stacked(shards, axis: 0)
      if shards[0].dtype == .uint32 {
        try stackAffineMetadata(original, canonical: canonical, weights: &weights)
      }
    }
    let name = "e_score_correction_bias"
    guard let bias = weights[name], bias.dtype.isFloatingPoint, bias.shape == [layout.count]
    else { throw invalidWeight(name) }
    weights[name] = bias.asType(.float32)
    return weights
  }

  private func stackAffineMetadata(
    _ original: String, canonical: String, weights: inout [String: MLXArray]
  ) throws {
    for suffix in ["scales", "biases"] {
      let key = "switch_mlp.\(canonical).\(suffix)"
      let parts = try (0..<layout.count).map { index in
        let path = "experts.\(index).\(original).\(suffix)"
        guard let part = weights.removeValue(forKey: path), part.dtype.isFloatingPoint
        else { throw invalidWeight(path) }
        return part
      }
      guard parts.allSatisfy({ $0.shape == parts[0].shape && $0.dtype == parts[0].dtype })
      else { throw invalidWeight(key) }
      weights[key] = stacked(parts, axis: 0)
    }
  }

  private func invalidWeight(_ name: String) -> ModelFactoryError {
    .invalidConfiguration("Kimi K3 expert checkpoint has a missing or incompatible tensor \(name).")
  }
}
