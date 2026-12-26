//
//  GatedMLP.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

final class GatedMLP: Module, UnaryLayer {
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "down_proj") var down: Linear
  @ModuleInfo(key: "up_proj") var up: Linear

  init(dimensions: Int, hiddenDimensions: Int) {
    _gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    _down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
    _up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let gated = gate(x)
    let input = up(x)
    guard gated.dtype == input.dtype else { return down(silu(gated) * input) }
    return down(compiledSiluProduct(gated, input))
  }
}

// MARK: - ExpertRouter

protocol ExpertRouter: Module {
  /// Select expert IDs and their weights for each token.
  func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray)
}

// MARK: - RoutedMLP

/// Combine the selected experts with the experts that every token uses.
final class RoutedMLP: Module, UnaryLayer {
  let gate: any ExpertRouter
  @ModuleInfo(key: "switch_mlp") var experts: SwitchGLU
  @ModuleInfo(key: "shared_experts") var shared: GatedMLP

  init(
    dimensions: Int,
    expertDimensions: Int,
    expertCount: Int,
    sharedCount: Int,
    gate: any ExpertRouter
  ) {
    self.gate = gate
    _experts.wrappedValue = SwitchGLU(
      inputDims: dimensions, hiddenDims: expertDimensions, numExperts: expertCount)
    _shared.wrappedValue = GatedMLP(
      dimensions: dimensions, hiddenDimensions: expertDimensions * sharedCount)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let (ids, weights) = gate(x)
    let rows = experts(x, ids)
    return weightedExpertSum(rows, weights).asType(rows.dtype) + shared(x)
  }
}
