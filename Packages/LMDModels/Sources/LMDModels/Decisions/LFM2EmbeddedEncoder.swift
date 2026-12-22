//
//  LFM2EmbeddedEncoder.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// LFM2 accepts input embeddings from the decision model.
final class LFM2EmbeddedEncoder: Module {
  private let layers: [LFM2DecoderLayer]
  @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

  init(_ config: LFM2Configuration, width: Int) throws {
    _ = try Self.geometry(config, width: width)
    layers = (0..<config.hiddenLayers).map { LFM2DecoderLayer(config, layerIdx: $0) }
    _embeddingNorm.wrappedValue = RMSNorm(dimensions: width, eps: config.normEps)
  }

  struct Geometry {
    let layers: Int
    let heads: Int
    let intermediate: Int
  }

  static func geometry(_ config: LFM2Configuration, width: Int) throws -> Geometry {
    try config.validateModelConfiguration()
    let reservedIntermediate =
      Double(config.blockFFDim)
      * max(1, Double(config.blockFFNDimMultiplier)) + Double(config.blockMultipleOf)
    let rotaryPair = 2
    guard config.hiddenSize == width, config.headDimensions.isMultiple(of: rotaryPair),
      let intermediate = Int(exactly: reservedIntermediate.rounded(.up)), intermediate > 0
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check LFM2 encoder width and rotary head size.")
    }
    return Geometry(
      layers: config.hiddenLayers, heads: config.attentionHeads, intermediate: intermediate)
  }

  func callAsFunction(_ embeddings: MLXArray, attention: any KVCache) throws -> MLXArray {
    var hidden = embeddings
    for layer in layers {
      try Task.checkCancellation()
      hidden = layer(
        hidden,
        attentionMask: .none,
        ssmMask: nil,
        cache: layer.isAttentionLayer ? attention : nil)
    }
    return embeddingNorm(hidden)
  }
}
