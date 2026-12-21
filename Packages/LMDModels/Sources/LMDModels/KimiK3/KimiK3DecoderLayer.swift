//
//  KimiK3DecoderLayer.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

final class KimiK3DenseMLP: Module {
  let activation: KimiK3SiTU
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "up_proj") var up: Linear
  @ModuleInfo(key: "down_proj") var down: Linear

  init(_ config: KimiK3TextConfiguration, intermediate: Int? = nil) {
    let width = intermediate ?? config.intermediate
    activation = KimiK3SiTU(beta: config.activationBeta, linearBeta: config.activationLinearBeta)
    _gate.wrappedValue = Linear(config.hidden, width, bias: false)
    _up.wrappedValue = Linear(config.hidden, width, bias: false)
    _down.wrappedValue = Linear(width, config.hidden, bias: false)
    super.init()
  }

  func callAsFunction(_ input: MLXArray) -> MLXArray {
    down(activation(gate(input), up(input)))
  }
}

// MARK: - KimiK3ResidualBlocks

struct KimiK3ResidualBlocks {
  let epsilon: Float
  private var history: [(values: MLXArray, inverseRMS: MLXArray)] = []

  init(epsilon: Float) {
    self.epsilon = epsilon
  }

  mutating func append(_ input: MLXArray) {
    history.append((input, inverseRMS(input.asType(.float32))))
  }

  func combined(_ current: MLXArray, projection: Linear, norm: RMSNorm) -> MLXArray {
    guard !history.isEmpty else { return current }
    let weight = projection.weight.reshaped(-1).asType(.float32) * norm.weight.asType(.float32)
    let partial = current.asType(.float32)
    let partialScore = partial.matmul(weight) * inverseRMS(partial)
    let scores = history.map { $0.values.asType(.float32).matmul(weight) * $0.inverseRMS }
    let probabilities = softmax(stacked(scores + [partialScore], axis: 0), axis: 0, precise: true)
    let values = stacked(history.map { $0.values.asType(.float32) } + [partial], axis: 0)
    return (values * expandedDimensions(probabilities, axis: -1)).sum(axis: 0).asType(current.dtype)
  }

  private func inverseRMS(_ values: MLXArray) -> MLXArray {
    rsqrt((values * values).mean(axis: -1) + epsilon)
  }
}

// MARK: - KimiK3DecoderLayer

final class KimiK3DecoderLayer: Module {
  let startsBlock: Bool
  @ModuleInfo(key: "self_attn") var attention: Module
  @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
  @ModuleInfo(key: "self_attention_res_proj") var attentionProjection: Linear?
  @ModuleInfo(key: "self_attention_res_norm") var attentionNorm: RMSNorm?
  @ModuleInfo(key: "mlp_res_proj") var feedForwardProjection: Linear?
  @ModuleInfo(key: "mlp_res_norm") var feedForwardNorm: RMSNorm?
  @ModuleInfo var mlp: Module

  init(_ config: KimiK3TextConfiguration, index: Int) throws {
    startsBlock = config.residualBlockSize.map { index.isMultiple(of: $0) } ?? false
    if config.recurrentLayers.contains(index + 1) {
      _attention.wrappedValue = try KimiK3DeltaAttention(
        config.delta, hidden: config.hidden, epsilon: config.epsilon)
    } else {
      let sparse = config.sparseIndexer.flatMap { $0.layers.contains(index + 1) ? $0 : nil }
      _attention.wrappedValue = try KimiK3MLAAttention(
        config.latent, indexer: sparse, epsilon: config.epsilon)
    }
    _inputNorm.wrappedValue = RMSNorm(dimensions: config.hidden, eps: config.epsilon)
    _postNorm.wrappedValue = RMSNorm(dimensions: config.hidden, eps: config.epsilon)
    if config.residualBlockSize != nil {
      _attentionProjection.wrappedValue = Linear(config.hidden, 1, bias: false)
      _attentionNorm.wrappedValue = RMSNorm(dimensions: config.hidden, eps: config.epsilon)
      _feedForwardProjection.wrappedValue = Linear(config.hidden, 1, bias: false)
      _feedForwardNorm.wrappedValue = RMSNorm(dimensions: config.hidden, eps: config.epsilon)
    }
    if let layout = config.expertLayout, layout.includesLayer(index) {
      _mlp.wrappedValue = KimiK3MoE(config, layout: layout)
    } else {
      _mlp.wrappedValue = KimiK3DenseMLP(config)
    }
    super.init()
  }

  func makeCache() -> any KVCache {
    if let latent = attention as? KimiK3MLAAttention { return latent.makeCache() }
    return MambaCache()
  }

  private func attend(_ input: MLXArray, cache: (any KVCache)?) -> MLXArray {
    if let delta = attention as? KimiK3DeltaAttention {
      precondition(cache == nil || cache is MambaCache, "Kimi K3 KDA requires recurrent state.")
      return delta(input, cache: cache as? MambaCache)
    }
    let layer = requiredKimiLayer(attention as? KimiK3MLAAttention)
    return layer(input, cache: cache)
  }

  func callAsFunction(
    _ input: MLXArray, cache: (any KVCache)?, blocks: inout KimiK3ResidualBlocks
  ) -> MLXArray {
    guard let attentionProjection, let attentionNorm, let feedForwardProjection,
      let feedForwardNorm
    else {
      let attended = input + attend(inputNorm(input), cache: cache)
      return attended + feedForward(postNorm(attended))
    }
    let mixed = blocks.combined(input, projection: attentionProjection, norm: attentionNorm)
    if startsBlock { blocks.append(input) }
    let attended = attend(inputNorm(mixed), cache: cache)
    let partial = startsBlock ? attended : input + attended
    let mixedFFN = blocks.combined(
      partial, projection: feedForwardProjection, norm: feedForwardNorm)
    return partial + feedForward(postNorm(mixedFFN))
  }

  func checkpointWeights(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
    if let delta = attention as? KimiK3DeltaAttention {
      return try delta.checkpointWeights(weights)
    }
    let layer = requiredKimiLayer(attention as? KimiK3MLAAttention)
    return try layer.checkpointWeights(weights)
  }

  private func feedForward(_ input: MLXArray) -> MLXArray {
    if let experts = mlp as? KimiK3MoE { return experts(input) }
    let layer = requiredKimiLayer(mlp as? KimiK3DenseMLP)
    return layer(input)
  }
}

func requiredKimiLayer<Layer>(_ layer: Layer?) -> Layer {
  precondition(layer != nil, "Expected a configured Kimi K3 layer of type \(Layer.self).")
  return layer.unsafelyUnwrapped
}
