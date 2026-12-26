//
//  MiniMaxM3Model.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

// MARK: - MiniMaxM3Configuration

extension MiniMaxM3Configuration {
  /// Clamp the gate from above and the input on both sides before applying SwiGLU.
  func clampedSwiGLU(_ input: MLXArray, gate: MLXArray) -> MLXArray {
    // Plain Float bounds preserve the activation precision. An MLXArray bound promotes it to FP32.
    let clampedGate = clip(gate, max: limit)
    let clampedInput = clip(input, min: -limit, max: limit)
    return clampedGate * sigmoid(alpha * clampedGate) * (clampedInput + 1)
  }
}

// MARK: - MiniMaxM3FeedForward

final class MiniMaxM3FeedForward: Module, UnaryLayer {
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "up_proj") var up: Linear
  @ModuleInfo(key: "down_proj") var down: Linear
  private let config: MiniMaxM3Configuration

  init(_ config: MiniMaxM3Configuration) {
    self.config = config
    _gate.wrappedValue = Linear(config.hiddenSize, config.denseIntermediateSize, bias: false)
    _up.wrappedValue = Linear(config.hiddenSize, config.denseIntermediateSize, bias: false)
    _down.wrappedValue = Linear(config.denseIntermediateSize, config.hiddenSize, bias: false)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    down(config.clampedSwiGLU(up(x), gate: gate(x)))
  }
}

// MARK: - MiniMaxM3Experts

final class MiniMaxM3Experts: Module, UnaryLayer {
  let config: MiniMaxM3Configuration
  @ModuleInfo var gate: Linear
  @ModuleInfo(key: "switch_mlp") var experts: FusedGateUpSwitchGLU
  @ParameterInfo(key: "e_score_correction_bias") var correction: MLXArray

  init(_ config: MiniMaxM3Configuration) {
    self.config = config
    _gate.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
    _correction.wrappedValue = .zeros([config.numExperts])
    _experts.wrappedValue = FusedGateUpSwitchGLU(
      inputDims: config.hiddenSize,
      hiddenDims: config.intermediateSize,
      numExperts: config.numExperts + 1,
      activation: MLXNN.silu
    ) { gate, up in
      config.clampedSwiGLU(up, gate: gate)
    }
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let scores = sigmoid(gate(x).asType(.float32))
    let count = config.expertsPerToken
    // Correction affects selection only. Combine the original scores in expert ID order.
    let best = argSort(-(scores + correction), axis: -1)[.ellipsis, ..<count]
    let selected = MLX.sorted(best, axis: -1)
    let raw = takeAlong(scores, selected, axis: -1)
    let epsilon: Float = 1e-20
    let weights = raw / (raw.sum(axis: -1, keepDims: true) + epsilon)
    let shared = MLXArray.full(
      [x.dim(0), x.dim(1), 1], values: MLXArray(config.numExperts), dtype: selected.dtype)
    let result = experts(x, concatenated([selected, shared], axis: -1))
    let routed = result[.ellipsis, ..<count, 0...].asType(.float32)
    let weighted = (routed * weights[.ellipsis, .newAxis]).asType(result.dtype)
    var sum = weighted[.ellipsis, 0, 0...]
    for index in 1..<count {
      sum += weighted[.ellipsis, index, 0...]
    }
    let scaled = (sum.asType(.float32) * config.routedScalingFactor).asType(result.dtype)
    return scaled + result[.ellipsis, count, 0...]
  }
}

// MARK: - MiniMaxM3Layer

final class MiniMaxM3Layer: Module {
  @ModuleInfo(key: "self_attn") var attention: MiniMaxM3Attention
  @ModuleInfo(key: "input_layernorm") var inputNorm: MiniMaxM3Norm
  @ModuleInfo(key: "post_attention_layernorm") var postNorm: MiniMaxM3Norm
  @ModuleInfo var feedForward: any UnaryLayer

  init(_ config: MiniMaxM3Configuration, layer: Int) {
    _attention.wrappedValue = MiniMaxM3Attention(config, layer: layer)
    _inputNorm.wrappedValue = MiniMaxM3Norm(config.hiddenSize, config.rmsNormEps)
    _postNorm.wrappedValue = MiniMaxM3Norm(config.hiddenSize, config.rmsNormEps)
    if config.moeLayers[layer] {
      _feedForward = ModuleInfo(wrappedValue: MiniMaxM3Experts(config), key: "block_sparse_moe")
    } else {
      _feedForward = ModuleInfo(wrappedValue: MiniMaxM3FeedForward(config), key: "mlp")
    }
  }

  func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
    let residual = x + attention(inputNorm(x), cache: cache)
    return residual + feedForward(postNorm(residual))
  }
}

// MARK: - MiniMaxM3Decoder

final class MiniMaxM3Decoder: Module {
  @ModuleInfo(key: "embed_tokens") var embedding: Embedding
  @ModuleInfo var layers: [MiniMaxM3Layer]
  @ModuleInfo var norm: MiniMaxM3Norm

  init(_ config: MiniMaxM3Configuration) {
    _embedding.wrappedValue = Embedding(
      embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
    _layers.wrappedValue = (0..<config.hiddenLayers).map { MiniMaxM3Layer(config, layer: $0) }
    _norm.wrappedValue = MiniMaxM3Norm(config.hiddenSize, config.rmsNormEps)
  }
}

// MARK: - MiniMaxM3Model

public final class MiniMaxM3Model: Module, LLMModel, KVCacheDimensionProvider,
  InputOnlyEmbeddingsProviding
{
  public let configuration: MiniMaxM3Configuration
  public let kvHeads: [Int]
  public var kvCacheStart: KVCacheStart { .deferred }
  public var vocabularySize: Int { configuration.vocabularySize }
  public var loraLayers: [Module] { model.layers }
  public var inputOnlyEmbeddings: [Embedding] { [model.embedding] }
  @ModuleInfo var model: MiniMaxM3Decoder
  @ModuleInfo(key: "lm_head") var head: Linear

  static func create(_ data: Data) throws -> any LanguageModel {
    MiniMaxM3Model(try JSONDecoder.json5().decode(MiniMaxM3Configuration.self, from: data))
  }

  public init(_ config: MiniMaxM3Configuration) {
    self.configuration = config
    self.kvHeads = Array(repeating: config.kvHeads, count: config.hiddenLayers)
    _model.wrappedValue = MiniMaxM3Decoder(config)
    _head.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    guard parameters?.maxKVSize == nil, parameters?.kvCache == nil,
      parameters?.kvBits == nil, parameters?.kvScheme == nil,
      parameters?.attentionFormat == nil, parameters?.activeAttention == nil
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use full native attention and index history for MiniMax M3.")
    }
    return configuration.sparseLayers.map { sparse -> KVCache in
      if sparse { return CacheList(KVCacheSimple(), KVCacheSimple()) }
      return KVCacheSimple()
    }
  }

  public func prepare(
    _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    let tokens = input.text.tokens
    guard input.image == nil, input.video == nil, input.audio == nil,
      input.text.mask == nil, tokens.ndim == 1
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Supply one unpadded text prompt and a MiniMax M3 cache.")
    }
    try validateCache(cache, tokenCount: tokens.size)
    return try prepareAll(input.text, cache: cache, state: state, prefill: prefill)
  }

  func validateCache(_ cache: [KVCache], tokenCount: Int) throws {
    guard cache.count == configuration.hiddenLayers, tokenCount > 0 else {
      throw ModelFactoryError.invalidConfiguration(
        "Supply a complete MiniMax M3 cache and prompt.")
    }
    var prefix: Int?
    for (layer, entry) in cache.enumerated() {
      let main: KVCache
      if configuration.sparseLayers[layer] {
        guard let pair = entry as? CacheList, pair.metaState.first == "2",
          pair[0] is KVCacheSimple, pair[1] is KVCacheSimple,
          pair[0].offset == pair[1].offset
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Restore both MiniMax M3 attention and index history.")
        }
        main = pair[0]
        pair.offset = main.offset
      } else {
        main = entry
      }
      guard main is KVCacheSimple, prefix == nil || prefix == main.offset else {
        throw ModelFactoryError.invalidConfiguration(
          "Inconsistent MiniMax M3 cache offsets.")
      }
      prefix = main.offset
    }
    guard let prefix, prefix <= configuration.maxPositionEmbeddings - tokenCount else {
      throw ModelFactoryError.invalidConfiguration("Shorten the MiniMax M3 prompt.")
    }
  }

  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    forward(embeddings: embedTokens(inputs), cache: cache)
  }

  func embedTokens(_ tokens: MLXArray) -> MLXArray {
    model.embedding(tokens)
  }

  func forward(embeddings: MLXArray, cache: [KVCache]?) -> MLXArray {
    var x = embeddings
    for (index, layer) in model.layers.enumerated() {
      x = layer(x, cache: cache?[index])
    }
    return head(model.norm(x))
  }

  public var excludedCheckpointNamespaces: [String] {
    ["vision_tower", "multi_modal_projector", "patch_merge_mlp"]
  }

  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    let mapped = try checkpoint.mapNames { original in
      if excludedCheckpointNamespaces.contains(where: { original.hasPrefix($0 + ".") }) {
        return nil
      }
      if original.hasPrefix("language_model.") {
        return String(original.dropFirst("language_model.".count))
      }
      return original
    }
    let matrixRank = 2
    let minimumBits = 2
    let maximumBits = 6
    let supportedBits = minimumBits...maximumBits
    let smallGroup = 32
    let mediumGroup = 64
    let largeGroup = 128
    let groupSizes = [smallGroup, mediumGroup, largeGroup]
    let weights = mapped.weights
    var remaining = Set(weights.keys)
    for (name, expected) in parameters().flattened() {
      guard let tensor = weights[name] else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing MiniMax M3 tensor \(name). Use the converted packed experts.")
      }
      remaining.remove(name)
      let path = String(name.dropLast(".weight".count))
      if name.hasSuffix(".weight"), let scales = weights[path + ".scales"] {
        guard expected.ndim >= matrixRank, let bias = weights[path + ".biases"],
          let spec = mapped.perLayerQuantization?.quantization(layer: path),
          spec.mode == .affine, supportedBits.contains(spec.bits) || spec.bits == UInt8.bitWidth,
          groupSizes.contains(spec.groupSize),
          expected.dim(-1).isMultiple(of: spec.groupSize),
          tensor.dtype == .uint32, bias.dtype == scales.dtype,
          scales.dtype.isFloatingPoint, scales.shape == bias.shape,
          scales.shape == Array(expected.shape.dropLast()) + [
            expected.dim(-1) / spec.groupSize
          ],
          tensor.shape == Array(expected.shape.dropLast()) + [
            expected.dim(-1) / UInt32.bitWidth * spec.bits
          ]
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Check the MiniMax M3 affine weights and settings for \(path).")
        }
        remaining.remove(path + ".scales")
        remaining.remove(path + ".biases")
      } else {
        guard tensor.dtype.isFloatingPoint, tensor.shape == expected.shape else {
          throw ModelFactoryError.invalidConfiguration(
            "Invalid MiniMax M3 tensor \(name).")
        }
      }
    }
    if let name = remaining.min() {
      throw ModelFactoryError.invalidConfiguration("Unexpected MiniMax M3 tensor \(name).")
    }
    return mapped
  }
}
