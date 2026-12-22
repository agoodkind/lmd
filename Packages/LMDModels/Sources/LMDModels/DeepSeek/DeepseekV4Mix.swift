//
//  DeepseekV4Mix.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

private let streamAxis = 2
private let rowAxis = -2
private let mixingGates = 2
private let mixtureIndex = 2
private let scaleCount = 3
private let denominatorFloor: Float = 1e-20

/// The pre and post coefficients mix the residual streams with a sublayer.
/// Sinkhorn normalization balances each row and column of the residual matrix.
final class DeepseekV4Mix: Module {
  @ParameterInfo var fn: MLXArray
  @ParameterInfo var base: MLXArray
  @ParameterInfo var scale: MLXArray
  let config: any HyperConnectionLayout

  init(_ config: any HyperConnectionLayout, head: Bool = false) {
    self.config = config
    let size = head ? config.streams : (mixingGates + config.streams) * config.streams
    _fn.wrappedValue = MLXArray.zeros([size, config.streams * config.hiddenSize])
    _base.wrappedValue = MLXArray.zeros([size])
    _scale.wrappedValue = MLXArray.ones([head ? 1 : scaleCount])
    super.init()
  }

  func balance(_ logits: MLXArray) -> MLXArray {
    let eps = config.hcEpsilon
    var mix = MLX.softmax(logits, axis: -1, precise: true) + eps
    for index in 0..<config.iterations {
      if index > 0 { mix /= (mix.sum(axis: -1, keepDims: true) + eps) }
      mix /= (mix.sum(axis: rowAxis, keepDims: true) + eps)
    }
    return mix
  }

  func callAsFunction(
    _ input: MLXArray, body: ((MLXArray) -> MLXArray)? = nil
  ) -> MLXArray {
    mix(input, previous: nil, body: body).output
  }

  static func collapse(_ input: MLXArray, with pre: MLXArray) -> MLXArray {
    (pre.expandedDimensions(axis: -1) * input.asType(.float32)).sum(axis: streamAxis).asType(
      input.dtype)
  }

  // V4.1 applies the previous sublayer's coefficients to the current residual streams.
  func mix(
    _ input: MLXArray, previous: MLXArray?, body: ((MLXArray) -> MLXArray)?
  ) -> (output: MLXArray, pre: MLXArray) {
    let streams = config.streams
    let x = input.asType(.float32)
    let flat = x.reshaped(x.dim(0), x.dim(1), -1)
    let z = MLXFast.rmsNorm(flat, weight: .mlxNone, eps: config.epsilon)
    let mixes = matmul(z, fn.asType(.float32).T)
    let pre =
      sigmoid(mixes[.ellipsis, ..<streams] * scale[0] + base[..<streams])
      + config.hcEpsilon
    let collapsed = Self.collapse(input, with: previous ?? pre)
    guard let body else { return (collapsed, pre) }
    let range = streams..<(mixingGates * streams)
    let post = Float(mixingGates) * sigmoid(mixes[.ellipsis, range] * scale[1] + base[range])
    let raw =
      mixes[.ellipsis, (mixingGates * streams)...] * scale[mixtureIndex]
      + base[(mixingGates * streams)...]
    let matrix = balance(raw.reshaped(x.dim(0), x.dim(1), streams, streams))
    let update = body(collapsed).asType(.float32).expandedDimensions(axis: streamAxis)
    let residual = matmul(matrix.swappedAxes(-1, rowAxis), x)
    return ((post.expandedDimensions(axis: -1) * update + residual).asType(input.dtype), pre)
  }
}

// MARK: - DeepseekV4Gate

final class DeepseekV4Gate: Module {
  @ParameterInfo var weight: MLXArray
  @ParameterInfo(key: "tid2eid") var table: MLXArray?
  @ParameterInfo(key: "e_score_correction_bias") var bias: MLXArray?
  let topK: Int
  let multiplier: Float
  let temperature: Float?

  init(_ config: any DeepseekV4Layout, layer: Int) {
    topK = config.topK
    temperature = config.gateTemperature
    multiplier = config.routeScale
    _weight.wrappedValue = MLXArray.zeros([config.experts, config.hiddenSize])
    if layer < config.hashLayers {
      _table.wrappedValue = MLXArray.zeros([config.vocabulary, config.topK], dtype: .int32)
    } else {
      _bias.wrappedValue = MLXArray.zeros([config.experts])
    }
    super.init()
  }

  func callAsFunction(_ x: MLXArray, tokens: MLXArray) -> (MLXArray, MLXArray) {
    let logits: MLXArray
    if let temperature {
      logits = matmul(x.asType(.float32), weight.asType(.float32).T) / temperature
    } else {
      logits = matmul(x, weight.T).asType(.float32)
    }
    let scores = sqrt(softplus(logits))
    let ids: MLXArray
    if let table {
      ids = table[tokens].asType(.int32)
    } else {
      let corrected = scores + requiredDeepseekLayer(bias)
      let order =
        temperature == nil
        ? argPartition(-corrected, kth: topK - 1, axis: -1)
        : argSort(-corrected, axis: -1)
      ids = order[.ellipsis, ..<topK]
    }
    // The correction bias affects selection only.
    let chosen = takeAlong(scores, ids, axis: -1)
    return (ids, chosen / (chosen.sum(axis: -1, keepDims: true) + denominatorFloor) * multiplier)
  }
}

// MARK: - DeepseekV4Shared

final class DeepseekV4Shared: Module, UnaryLayer {
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "up_proj") var up: Linear
  @ModuleInfo(key: "down_proj") var down: Linear
  let limit: Float
  let precise: Bool

  init(_ config: any DeepseekV4Layout) {
    precise = config.gateTemperature != nil
    limit = config.limit
    _gate.wrappedValue = Linear(config.hiddenSize, config.intermediate, bias: false)
    _up.wrappedValue = Linear(config.hiddenSize, config.intermediate, bias: false)
    _down.wrappedValue = Linear(config.intermediate, config.hiddenSize, bias: false)
    super.init()
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    down(ExpertStream.limitedProduct(gate(x), up(x), limit: limit, precise: precise))
  }
}

// MARK: - DeepseekV4MoE

final class DeepseekV4MoE: Module {
  let gate: DeepseekV4Gate
  let layer: Int
  let streaming: Qwen4ExpertStreaming?
  @ModuleInfo(key: "switch_mlp") var experts: SwitchGLU?
  @ModuleInfo(key: "shared_experts") var shared: DeepseekV4Shared

  init(_ config: any DeepseekV4Layout, layer: Int, streaming: Qwen4ExpertStreaming? = nil) {
    gate = DeepseekV4Gate(config, layer: layer)
    self.layer = layer
    self.streaming = streaming
    if streaming == nil {
      _experts.wrappedValue = SwitchGLU(
        inputDims: config.hiddenSize,
        hiddenDims: config.intermediate,
        numExperts: config.experts,
        activation: silu
      ) { left, right in
        ExpertStream.limitedProduct(
          left, right, limit: config.limit, precise: config.gateTemperature != nil)
      }
    }
    _shared.wrappedValue = DeepseekV4Shared(config)
    super.init()
  }

  func callAsFunction(_ x: MLXArray, tokens: MLXArray) -> MLXArray {
    let (ids, weights) = gate(x, tokens: tokens)
    if let streaming {
      let routed = streaming.reduce(x, indices: ids, weights: weights, layer: layer)
      if gate.temperature != nil {
        return (routed + shared(x).asType(.float32)).asType(x.dtype)
      }
      return routed + shared(x)
    }
    let routed = requiredDeepseekLayer(experts)(x, ids)
    if gate.temperature != nil {
      let combined = weightedExpertSum(routed.asType(.float32), weights)
      return (combined + shared(x).asType(.float32)).asType(x.dtype)
    }
    return weightedExpertSum(routed, weights.asType(routed.dtype)) + shared(x)
  }
}

func requiredDeepseekLayer<Layer>(_ value: Layer?) -> Layer {
  precondition(value != nil, "DeepSeek V4 requires a configured \(Layer.self).")
  return value.unsafelyUnwrapped
}
