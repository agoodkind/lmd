//
//  Qwen4DeltaNet.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXNN

public final class Qwen4DeltaNet: Module {
  let args: Qwen4MoEConfiguration
  let conv1d: Conv1d
  let norm: RMSNorm
  @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
  @ParameterInfo(key: "A_log") var aLog: MLXArray
  @ModuleInfo(key: "in_proj_qkv") var qkv: Linear
  @ModuleInfo(key: "in_proj_z") var gate: Linear
  @ModuleInfo(key: "in_proj_a") var decay: Linear
  @ModuleInfo(key: "in_proj_b") var updateGate: Linear
  @ModuleInfo(key: "out_proj") var output: Linear

  public init(_ config: Qwen4MoEConfiguration) {
    args = config
    let values = config.linearNumValueHeads * config.linearValueHeadDim
    let pair = 2
    let channels = pair * config.linearNumKeyHeads * config.linearKeyHeadDim + values
    conv1d = Conv1d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: config.linearConvKernelDim,
      groups: channels,
      bias: false)
    norm = RMSNorm(dimensions: config.linearValueHeadDim, eps: config.rmsNormEps)
    _dtBias.wrappedValue = MLXArray.ones([config.linearNumValueHeads])
    _aLog.wrappedValue = MLXArray.zeros([config.linearNumValueHeads])
    _qkv.wrappedValue = Linear(config.hiddenSize, channels, bias: false)
    _gate.wrappedValue = Linear(config.hiddenSize, values, bias: false)
    _decay.wrappedValue = Linear(config.hiddenSize, config.linearNumValueHeads, bias: false)
    _updateGate.wrappedValue = Linear(config.hiddenSize, config.linearNumValueHeads, bias: false)
    _output.wrappedValue = Linear(values, config.hiddenSize, bias: false)
  }

  public typealias Update = (
    MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray?, MLXArray?, Bool
  ) -> (MLXArray, MLXArray)

  public struct Step {
    public let output: MLXArray
    public let history: MLXArray
    public let state: MLXArray
  }

  public func forward(
    _ x: MLXArray,
    mask: MLXArray?,
    lengths: MLXArray?,
    previous: (history: MLXArray?, state: MLXArray?),
    update: Update
  ) -> Step {
    let (batch, length, _) = x.shape3
    let keep = args.linearConvKernelDim - 1
    var projected = qkv(x)
    if let mask {
      projected = MLX.where(mask[.ellipsis, .newAxis], projected, 0)
    }
    let past = previous.history ?? MLXArray.zeros([batch, keep, projected.dim(-1)], dtype: x.dtype)
    let full = concatenated([past, projected], axis: 1)
    let next = qwen4History(full, count: keep, lengths: lengths)
    let width = args.linearKeyHeadDim
    let keySize = width * args.linearNumKeyHeads
    let valueIndex = 2
    let epsilon: Float = 1e-6
    let parts = MLX.split(silu(conv1d(full)), indices: [keySize, valueIndex * keySize], axis: -1)
    func normalize(_ part: MLXArray) -> MLXArray {
      let heads = part.reshaped(batch, length, args.linearNumKeyHeads, width)
      return MLXFast.rmsNorm(heads, weight: .mlxNone, eps: epsilon / Float(width))
    }
    let (attended, updated) = update(
      normalize(parts[0]) / Float(width),
      normalize(parts[1]) / sqrt(Float(width)),
      parts[valueIndex].reshaped(batch, length, args.linearNumValueHeads, args.linearValueHeadDim),
      decay(x),
      updateGate(x),
      aLog,
      dtBias,
      previous.state,
      mask,
      !training)
    let z = gate(x).asType(.float32)
    let weights = args.outputGateType == "sigmoid" ? sigmoid(z) : silu(z)
    let result = norm(attended).reshaped(batch, length, -1) * weights
    let gatedResult = output(result.asType(x.dtype))
    return Step(output: gatedResult, history: next, state: updated)
  }
}
