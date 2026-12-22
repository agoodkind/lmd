//
//  Qwen4Text.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXNN

public final class Qwen4Layer<Experts: Module & UnaryLayer>: Module {
  @ModuleInfo(key: "attn_hyper_connection") private var attentionMix: Qwen4Residual
  @ModuleInfo(key: "mlp_hyper_connection") private var expertMix: Qwen4Residual
  @ModuleInfo(key: "linear_attn") public private(set) var linear: Qwen4DeltaNet?
  @ModuleInfo(key: "self_attn") public private(set) var attention: Qwen4Attention?
  public let ple: Qwen4PLE?
  private let mlp: Experts

  init(_ config: Qwen4MoEConfiguration, layer: Int, experts: () -> Experts) {
    _attentionMix.wrappedValue = Qwen4Residual(config)
    _expertMix.wrappedValue = Qwen4Residual(config)
    mlp = experts()
    ple = config.pleLayerIds.firstIndex(of: layer + 1).map { Qwen4PLE(config, index: $0) }
    if config.layerTypes[layer] == "linear_attention" {
      _linear.wrappedValue = Qwen4DeltaNet(config)
    } else {
      _attention.wrappedValue = Qwen4Attention(config)
    }
  }

  public var eosTokenID: Int { attentionMix.args.eosTokenId }

  public func mix(_ hidden: MLXArray, capture: Bool, attend: @escaping (MLXArray) -> MLXArray) -> (
    MLXArray, MLXArray?
  ) {
    var captured: MLXArray?
    let attended = attentionMix(hidden) { input in
      if capture { captured = input }
      return attend(input)
    }
    return (expertMix(attended, block: mlp.callAsFunction), captured)
  }
}

// MARK: - Qwen4Text

public final class Qwen4Text<Experts: Module & UnaryLayer>: Module {
  @ModuleInfo(key: "embed_tokens") public private(set) var embedding: Embedding
  @ModuleInfo(key: "hyper_connection_mixer") private var mixer: Qwen4Residual
  public let layers: [Qwen4Layer<Experts>]
  let count: Int

  public init(_ args: Qwen4MoEConfiguration, experts: (Int) -> Experts) {
    count = args.hcCount
    _embedding.wrappedValue = Embedding(
      embeddingCount: args.vocabSize, dimensions: args.hiddenSize)
    layers = args.layerTypes.indices.map { index in
      Qwen4Layer(args, layer: index) { experts(index) }
    }
    _mixer.wrappedValue = Qwen4Residual(args, final: true)
  }

  public func callAsFunction(
    _ ids: MLXArray,
    embeddings: MLXArray? = nil,
    forward: (Int, Qwen4Layer<Experts>, MLXArray) -> (MLXArray, MLXArray?)
  ) -> (
    MLXArray, [Int: MLXArray]
  ) {
    var captured = [Int: MLXArray]()
    var hidden = tiled(embeddings ?? embedding(ids), repetitions: [1, 1, count])
    for (index, layer) in layers.enumerated() {
      let result = forward(index, layer, hidden)
      hidden = result.0
      if let feature = result.1 { captured[index] = feature }
    }
    return (mixer(hidden), captured)
  }
}
