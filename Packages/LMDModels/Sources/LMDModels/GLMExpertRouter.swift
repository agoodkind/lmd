//
//  GLMExpertRouter.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXNN

/// GLM-4.5V and GLM-5 Next use one expert group and sigmoid scores.
final class GLMExpertRouter: Module, ExpertRouter {
  private static let denominatorFloor: Float = 1e-20

  @ParameterInfo(key: "weight") var weight: MLXArray
  @ParameterInfo(key: "e_score_correction_bias") var correctionBias: MLXArray
  private let selected: Int
  private let normalizes: Bool
  private let scale: Float

  init(hiddenSize: Int, experts: Int, selected: Int, normalizes: Bool, scale: Float) {
    self.selected = selected
    self.normalizes = normalizes
    self.scale = scale
    _weight.wrappedValue = MLXArray.zeros([experts, hiddenSize])
    _correctionBias.wrappedValue = MLXArray.zeros([experts])
  }

  func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
    let scores = sigmoid(x.asType(.float32).matmul(weight.asType(.float32).T))
    // The correction bias changes the selected expert IDs. The original scores determine weights.
    let ids = argPartition(-(scores + correctionBias), kth: selected - 1, axis: -1)[
      .ellipsis, ..<selected]
    var weights = takeAlong(scores, ids, axis: -1)
    if normalizes {
      weights /= weights.sum(axis: -1, keepDims: true) + Self.denominatorFloor
    }
    return (ids, weights * scale)
  }
}
