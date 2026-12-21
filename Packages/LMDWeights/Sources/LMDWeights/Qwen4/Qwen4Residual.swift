//
//  Qwen4Residual.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXNN

final class Qwen4GroupNorm: Module, UnaryLayer {
  let weight: MLXArray
  let size: Int
  let eps: Float

  init(_ config: Qwen4MoEConfiguration) {
    weight = MLXArray.ones([config.width])
    size = config.hiddenSize
    eps = config.rmsNormEps
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let groups = x.reshaped(-1, size)
    return MLXFast.rmsNorm(groups, weight: .mlxNone, eps: eps).reshaped(x.shape) * weight
  }
}

// MARK: - Qwen4Residual

public final class Qwen4Residual: Module {
  @ModuleInfo(key: "hc_norm") var norm: Qwen4GroupNorm
  @ModuleInfo(key: "input_mix_weight_down") var down: Linear
  @ModuleInfo(key: "input_mix_weight_up") var up: Linear
  public let args: Qwen4MoEConfiguration

  public init(_ config: Qwen4MoEConfiguration, final: Bool = false) {
    args = config
    _norm.wrappedValue = Qwen4GroupNorm(config)
    let outputs = config.hcLowrank + (final ? 0 : config.hcCount)
    _down.wrappedValue = Linear(config.width, outputs, bias: false)
    _up.wrappedValue = Linear(config.hcLowrank, config.width, bias: false)
  }

  public func callAsFunction(_ x: MLXArray, block: ((MLXArray) -> MLXArray)? = nil) -> MLXArray {
    let grouped = [x.dim(0), x.dim(1), args.hcCount, args.hiddenSize]
    let normalized = norm(x)
    // Converted checkpoints append the residual gates to the low-rank projection.
    let projected = down(normalized) / Float(args.hcCount)
    let weights = sigmoid(up(silu(projected[.ellipsis, ..<args.hcLowrank])))
    let groupAxis = -2
    let injectionScale: Float = 2
    let mixed = (weights * normalized).reshaped(grouped).mean(axis: groupAxis)
    guard let block else { return mixed }
    let injection = injectionScale * sigmoid(projected[.ellipsis, args.hcLowrank...])
    return x
      + (block(mixed)[.ellipsis, .newAxis, 0...] * injection[.ellipsis, .newAxis]).reshaped(
        x.shape)
  }
}
