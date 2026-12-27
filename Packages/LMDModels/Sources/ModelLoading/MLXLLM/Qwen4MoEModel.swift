//
//  Qwen4MoEModel.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDWeights
import MLX
import MLXLMCommon
import MLXNN

typealias Qwen4MLP = Qwen4Experts<Qwen3NextMLP, SwitchGLU>

// MARK: - Qwen4MoEModel

public final class Qwen4MoEModel: Module, LLMModel, KVCacheDimensionProvider {
  let model: Qwen4Text<Qwen4MLP>
  @ModuleInfo(key: "lm_head") var lmHead: Linear?
  public let vocabularySize: Int
  public let kvHeads: [Int]
  public var kvCacheStart: KVCacheStart { .deferred }
  public var loraLayers: [Module] { model.layers }

  public let expertStreaming: Qwen4ExpertStreaming?

  private let cacheLock = NSLock()
  private var madeCache = false
  private var attentionFormat: AttentionCacheFormat?

  // Cache selection must finish before generation allocates the first layer.
  public func enableAttentionCache(_ format: AttentionCacheFormat) throws {
    try cacheLock.withLock {
      guard !madeCache, attentionFormat == nil || attentionFormat == format else {
        throw ModelFactoryError.invalidConfiguration(
          "Select one attention format before creating a Qwen4 cache."
        )
      }
      guard let attention = model.layers.compactMap(\.attention).first else {
        throw ModelFactoryError.invalidConfiguration(
          "Qwen4 cache selection requires an attention layer."
        )
      }
      _ = try format.makeLayer(
        kvHeads: attention.args.numKeyValueHeads,
        headDim: attention.args.headDim
      )
      attentionFormat = format
    }
  }

  public static func create(_ data: Data) throws -> Qwen4MoEModel {
    try create(data, streamingFrom: nil)
  }

  public static func create(_ data: Data, streamingFrom directory: URL?) throws -> Qwen4MoEModel {
    guard let directory else {
      return Qwen4MoEModel(try Qwen4MoEConfiguration.decode(data, using: .json5()))
    }
    let layout = try ExpertLayout(directory: directory, data: data)
    guard case .qwen4(let config) = layout.target else {
      throw ModelFactoryError.invalidConfiguration("Select Qwen4 MoE expert weights.")
    }
    return Qwen4MoEModel(config, streaming: Qwen4ExpertStreaming(layout: layout))
  }

  init(_ config: Qwen4MoEConfiguration, streaming: Qwen4ExpertStreaming? = nil) {
    expertStreaming = streaming
    vocabularySize = config.vocabSize
    kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
    model = Qwen4Text(config) { layer in
      Qwen4MLP(
        config,
        shared: {
          Qwen3NextMLP(
            dimensions: config.hiddenSize,
            hiddenDimensions: config.sharedExpertIntermediateSize
          )
        },
        experts: {
          streaming == nil
            ? SwitchGLU(
              inputDims: config.hiddenSize,
              hiddenDims: config.moeIntermediateSize,
              numExperts: config.numExperts
            ) : nil
        },
        reduce: { experts, x, indices, weights in
          if let streaming {
            return streaming.reduce(x, indices: indices, weights: weights, layer: layer)
          }
          precondition(experts != nil, "Qwen4 requires resident experts when streaming is off.")
          let expertAxis = -2
          let selected = experts.unsafelyUnwrapped(x, indices)
          return (selected * weights[.ellipsis, .newAxis]).sum(axis: expertAxis)
        }
      )
    }
    if !config.tieWordEmbeddings {
      _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
    }
  }

  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    forwardWithCapture(inputs, cache: cache, captureLayerIDs: []).0
  }

  public func embedTokens(_ ids: MLXArray) -> MLXArray { model.embedding(ids) }

  public func multimodalLogits(
    ids: MLXArray,
    embeddings: MLXArray,
    rotation: (MLXArray, MLXArray),
    cache: [KVCache]?,
    lastTokenOnly: Bool
  ) -> MLXArray {
    let angles = Qwen4Rotary(cosine: rotation.0, sine: rotation.1)
    let output = model(ids, cache: cache, capture: [], embeddings: embeddings, rotary: angles).0
    return projectLogits(lastTokenOnly ? output[0..., (-1)..., 0...] : output)
  }

  public func projectLogits(_ hidden: MLXArray) -> MLXArray {
    lmHead?(hidden) ?? model.embedding.asLinear(hidden)
  }

  public func forwardWithCapture(_ inputs: MLXArray, cache: [KVCache]?, captureLayerIDs: Set<Int>)
    -> (MLXArray, [Int: MLXArray])
  {
    let (output, features) = model(inputs, cache: cache, capture: captureLayerIDs)
    return (projectLogits(output), features)
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    let format = try cacheLock.withLock {
      if let requested = parameters?.attentionFormat, requested != attentionFormat {
        throw ModelFactoryError.invalidConfiguration(
          "Select the Qwen4 attention format on the loaded target."
        )
      }
      try attentionFormat?.validate(parameters)
      madeCache = true
      return attentionFormat
    }
    let cache: [KVCache] = try model.layers.map { layer -> KVCache in
      if layer.linear != nil {
        return Qwen4RecurrentCache(size: layer.recurrentSlotCount)
      }
      if let format, let attention = layer.attention {
        let storage = try format.makeLayer(
          kvHeads: attention.args.numKeyValueHeads,
          headDim: attention.args.headDim
        )
        return CacheList(storage, KVCacheSimple())
      }
      return CacheList(KVCacheSimple(), KVCacheSimple())
    }
    return try (parameters?.recurrentState ?? .fp32).configureGatedDelta(cache)
  }

  public var excludedCheckpointNamespaces: [String] {
    ["mtp", "model.mtp", "model.visual", "model.vision_tower", "visual", "vision_tower"]
      + (expertStreaming?.namespaces ?? [])
  }

  public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
    let result = try Qwen4Checkpoint.sanitize(
      weights: weights,
      excluding: excludedCheckpointNamespaces,
      tables: model.layers.map { $0.ple?.embedding }
    )
    return filterLMHeadWeights(from: result, tiedWordEmbeddings: lmHead == nil)
  }
}
