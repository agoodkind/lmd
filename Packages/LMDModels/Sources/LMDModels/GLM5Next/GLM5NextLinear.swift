//
//  GLM5NextLinear.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - GLM5NextLinearCache

final class GLM5NextLinearCache: BaseKVCache {
  var history: MLXArray?
  var matrix: MLXArray?

  override func innerState() -> [MLXArray] {
    [history, matrix].compactMap(\.self)
  }

  override func copy() -> any KVCache {
    let copy = GLM5NextLinearCache()
    copy.offset = offset
    copy.history = history
    copy.matrix = matrix
    return copy
  }
}

// MARK: - GLM5NextLinear

final class GLM5NextLinear: Module {
  private static let projections = 3
  let config: GLM5NextConfiguration.LinearConfiguration
  @ModuleInfo(key: "q_proj") var query: Linear
  @ModuleInfo(key: "k_proj") var key: Linear
  @ModuleInfo(key: "v_proj") var value: Linear
  @ModuleInfo var conv1d: Conv1d
  @ModuleInfo(key: "f_a_proj") var forgetA: Linear
  @ModuleInfo(key: "f_b_proj") var forgetB: Linear
  @ParameterInfo(key: "A_log") var aLog: MLXArray
  @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
  @ModuleInfo(key: "b_proj") var beta: Linear
  @ModuleInfo(key: "g_a_proj") var gateA: Linear
  @ModuleInfo(key: "g_b_proj") var gateB: Linear
  @ModuleInfo(key: "o_norm") var norm: RMSNorm
  @ModuleInfo(key: "o_proj") var output: Linear

  init(_ settings: GLM5NextConfiguration.Text) {
    config = settings.linear
    let dimension = settings.linear.dimension
    let width = settings.linear.heads * dimension
    _query.wrappedValue = Linear(settings.hiddenSize, width, bias: false)
    _key.wrappedValue = Linear(settings.hiddenSize, width, bias: false)
    _value.wrappedValue = Linear(settings.hiddenSize, width, bias: false)
    _conv1d.wrappedValue = Conv1d(
      inputChannels: Self.projections * width,
      outputChannels: Self.projections * width,
      kernelSize: settings.linear.kernel,
      groups: Self.projections * width,
      bias: false)
    _forgetA.wrappedValue = Linear(settings.hiddenSize, dimension, bias: false)
    _forgetB.wrappedValue = Linear(dimension, width, bias: false)
    _aLog.wrappedValue = MLXArray.zeros([settings.linear.heads])
    _dtBias.wrappedValue = MLXArray.zeros([width])
    _beta.wrappedValue = Linear(settings.hiddenSize, settings.linear.heads, bias: false)
    _gateA.wrappedValue = Linear(settings.hiddenSize, dimension, bias: false)
    _gateB.wrappedValue = Linear(dimension, width, bias: false)
    _norm.wrappedValue = RMSNorm(dimensions: dimension, eps: settings.epsilon)
    _output.wrappedValue = Linear(width, settings.hiddenSize, bias: false)
    super.init()
  }

  func callAsFunction(_ x: MLXArray, cache: GLM5NextLinearCache) -> MLXArray {
    let batch = x.dim(0)
    let count = x.dim(1)
    let shape = [batch, count, config.heads, config.dimension]
    let mixed = concatenated([query(x), key(x), value(x)], axis: -1)
    let history = config.kernel - 1
    let prior =
      cache.history ?? MLXArray.zeros([batch, history, mixed.dim(-1)], dtype: x.dtype)
    let convolution = concatenated([prior, mixed], axis: 1)
    cache.history = take(convolution, MLXArray(count..<count + history), axis: 1)
    cache.offset += count
    let rows = silu(conv1d(convolution)).split(parts: Self.projections, axis: -1)
    let valueIndex = 2
    let delta = KeywiseGatedDelta(
      forget: forgetB(forgetA(x)).reshaped(shape),
      beta: beta(x),
      aLog: aLog,
      dtBias: dtBias,
      lowerBound: config.lowerBound)
    let (result, state) = delta(
      query: rows[0].reshaped(shape),
      key: rows[1].reshaped(shape),
      value: rows[valueIndex].reshaped(shape),
      state: cache.matrix)
    cache.matrix = state
    let gate = sigmoid(gateB(gateA(x)).reshaped(shape).asType(.float32))
    let gated = (norm(result.asType(.float32)) * gate).asType(result.dtype)
    return output(gated.reshaped(batch, count, -1))
  }
}
