//
//  Qwen4Experts.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXNN

public final class Qwen4Experts<Shared: Module & UnaryLayer, Routed: Module>: Module, UnaryLayer {
  @ModuleInfo var gate: Linear
  @ModuleInfo(key: "switch_mlp") var experts: Routed?
  @ModuleInfo(key: "shared_expert") var shared: Shared
  @ModuleInfo(key: "shared_expert_gate") var sharedGate: Linear
  let count: Int
  let reduce: (Routed?, MLXArray, MLXArray, MLXArray) -> MLXArray

  public init(
    _ config: Qwen4MoEConfiguration,
    shared: () -> Shared,
    experts: () -> Routed?,
    reduce: @escaping (Routed?, MLXArray, MLXArray, MLXArray) -> MLXArray
  ) {
    count = config.numExpertsPerTok
    self.reduce = reduce
    _gate.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
    if let routed = experts() { _experts.wrappedValue = routed }
    _shared.wrappedValue = shared()
    _sharedGate.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
  }

  public func callAsFunction(_ x: MLXArray) -> MLXArray {
    let scores = gate(x.asType(.float32))
    let indices = argPartition(-scores, kth: count - 1, axis: -1)[.ellipsis, ..<count]
    let weights = softmax(takeAlong(scores, indices, axis: -1), axis: -1, precise: true)
    let routed = reduce(experts, x, indices, weights)
    return routed.asType(x.dtype) + sigmoid(sharedGate(x)) * shared(x)
  }
}
