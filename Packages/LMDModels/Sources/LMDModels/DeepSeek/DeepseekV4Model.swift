//
//  DeepseekV4Model.swift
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

private let streamAxis = 2
private let matrixRank = 2
private let packedBits = 4
private let elementsPerWord = 8
private let blockSize = 32
private let affineGroup = 64
private let affineBits = 8
private let maximumGroup = 128
private let lowestBits = 2
private let highestBits = 6

private final class DeepseekV4Layer: Module {
  let attn: DeepseekV4Attention
  let ffn: DeepseekV4MoE
  @ModuleInfo(key: "attn_norm") var attentionNorm: RMSNorm
  @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm
  @ModuleInfo(key: "attn_hc") var attentionMix: DeepseekV4Mix
  @ModuleInfo(key: "ffn_hc") var ffnMix: DeepseekV4Mix

  init(_ config: DeepseekV4Configuration, layer: Int, streaming: Qwen4ExpertStreaming?) {
    attn = DeepseekV4Attention(config, layer: layer)
    ffn = DeepseekV4MoE(config, layer: layer, streaming: streaming)
    _attentionNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.epsilon)
    _ffnNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.epsilon)
    _attentionMix.wrappedValue = DeepseekV4Mix(config)
    _ffnMix.wrappedValue = DeepseekV4Mix(config)
    super.init()
  }

  func callAsFunction(_ x: MLXArray, tokens: MLXArray, cache: DeepseekV4Cache) -> MLXArray {
    let normalized = attentionMix(x) { self.attn(self.attentionNorm($0), cache: cache) }
    return ffnMix(normalized) { self.ffn(self.ffnNorm($0), tokens: tokens) }
  }
}

// MARK: - DeepseekV4Text

private final class DeepseekV4Text: Module {
  @ModuleInfo(key: "embed_tokens") var embedding: Embedding
  @ModuleInfo(key: "hc_head") var head: DeepseekV4Mix
  let layers: [DeepseekV4Layer]
  let norm: RMSNorm
  let config: DeepseekV4Configuration

  init(_ config: DeepseekV4Configuration, streaming: Qwen4ExpertStreaming?) {
    self.config = config
    _embedding.wrappedValue = Embedding(
      embeddingCount: config.vocabulary, dimensions: config.hiddenSize)
    _head.wrappedValue = DeepseekV4Mix(config, head: true)
    layers = (0..<config.layers).map { DeepseekV4Layer(config, layer: $0, streaming: streaming) }
    norm = RMSNorm(dimensions: config.hiddenSize, eps: config.epsilon)
    super.init()
  }

  func callAsFunction(_ ids: MLXArray, cache: [KVCache]?) -> MLXArray {
    let tokens = ids.ndim == 1 ? ids.expandedDimensions(axis: 0) : ids
    let shape = [tokens.dim(0), tokens.dim(1), config.streams, config.hiddenSize]
    let embeddings = embedding(tokens).expandedDimensions(axis: streamAxis)
    var x = broadcast(embeddings, to: shape)
    for (index, layer) in layers.enumerated() {
      let storage: DeepseekV4Cache
      if let cache, !cache.isEmpty {
        storage = requiredDeepseekLayer(cache[index] as? DeepseekV4Cache)
      } else {
        storage = DeepseekV4Cache()
      }
      x = layer(x, tokens: tokens, cache: storage)
    }
    // Short prefixes update the index pool before attention starts reading its scores.
    if let cache, !cache.isEmpty { asyncEval(cache) }
    return norm(head(x))
  }
}

// MARK: - DeepseekV4Layout

extension DeepseekV4Layout {
  func groupOutput(in checkpoint: inout ModelCheckpoint, layer: String) throws {
    // Converted wo_a stores the output groups as adjacent row ranges.
    for suffix in ["weight", "scales", "biases"] {
      let name = layer + ".attn.wo_a." + suffix
      if let value = checkpoint.weights[name], value.ndim == matrixRank {
        guard value.dim(0) == groups * outputRank else {
          throw ModelFactoryError.invalidConfiguration(
            "Invalid grouped output \(name).")
        }
        checkpoint.weights[name] = value.reshaped(groups, outputRank, value.dim(1))
      }
    }
  }
}

// MARK: - DeepseekV4Model

public final class DeepseekV4Model: Module, LLMModel {
  private let model: DeepseekV4Text
  @ModuleInfo(key: "lm_head") var lmHead: Linear
  public let maxPositionEmbeddings: Int
  public let vocabularySize: Int
  public var loraLayers: [Module] { model.layers }
  public let expertStreaming: Qwen4ExpertStreaming?
  public var excludedCheckpointNamespaces: [String] {
    ["mtp", "model.mtp"] + (expertStreaming?.namespaces ?? [])
  }

  convenience init(_ config: DeepseekV4Configuration) {
    self.init(config, streaming: Qwen4ExpertStreaming.loadingDeepSeek)
  }

  init(_ config: DeepseekV4Configuration, streaming: Qwen4ExpertStreaming?) {
    expertStreaming = streaming
    model = DeepseekV4Text(config, streaming: streaming)
    maxPositionEmbeddings = config.maxPositionEmbeddings
    vocabularySize = config.vocabulary
    _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabulary, bias: false)
    super.init()
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    guard parameters?.maxKVSize == nil, parameters?.kvBits == nil,
      parameters?.kvScheme == nil, parameters?.kvCache == nil,
      parameters?.attentionFormat == nil
    else {
      throw ModelFactoryError.invalidConfiguration(
        "DeepSeek V4 requires its own window and compression schedule.")
    }
    return model.layers.map { _ in DeepseekV4Cache() }
  }

  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    lmHead(model(inputs, cache: cache))
  }

  public func nextTokenLogits(
    _ input: LMInput.Text, cache: [KVCache]?, state _: LMOutput.State?
  ) -> LMOutput {
    let hidden = model(input.tokens, cache: cache)
    return LMOutput(logits: lmHead(hidden[0..., (-1)..., 0...]))
  }

  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    var result = checkpoint
    if checkpoint.weights.keys.contains(where: { key in
      key.contains(".hc_attn.") || key.contains(".hc_ffn.")
    }) {
      guard expertStreaming == nil, model.config.hasLegacyProMetadata else {
        throw ModelFactoryError.invalidConfiguration(
          "The original Pro tensor names require the matching 8-bit Pro configuration.")
      }
      result = try normalizeLegacyPro(checkpoint)
    }
    for layer in model.layers.indices {
      try model.config.groupOutput(in: &result, layer: "model.layers.\(layer)")
    }
    return try Self.validate(result, for: self, experts: model.config.experts)
  }

  private func validateDenseWeights(_ weights: [String: MLXArray]) throws {
    // The published 8-bit archive packs every dense matrix except the routing gate.
    for (name, parameter) in parameters().flattened()
    where name.hasSuffix(".weight") && parameter.ndim >= matrixRank
      && !name.contains(".switch_mlp.") && !name.hasSuffix(".ffn.gate.weight")
    {
      let path = String(name.dropLast(".weight".count))
      guard weights[name]?.dtype == .uint32, weights[name]?.ndim == matrixRank,
        weights[path + ".scales"]?.dtype == .bfloat16,
        weights[path + ".scales"]?.ndim == matrixRank,
        weights[path + ".biases"]?.dtype == .bfloat16,
        weights[path + ".biases"]?.ndim == matrixRank
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Expected a flat 8-bit affine Pro projection at \(path).")
      }
    }
  }

  private static func validatePacked(
    _ name: String, parameter: MLXArray, checkpoint: ModelCheckpoint, expected: inout Set<String>
  ) throws {
    let weights = checkpoint.weights
    guard let value = weights[name] else {
      throw ModelFactoryError.invalidConfiguration("Missing tensor \(name).")
    }
    let path = String(name.dropLast(".weight".count))
    let prefix = Array(parameter.shape.dropLast())
    guard name.hasSuffix(".weight"), !name.hasSuffix(".ffn.gate.weight"),
      parameter.ndim >= matrixRank, value.dtype == .uint32,
      let spec = checkpoint.perLayerQuantization?.quantization(layer: path),
      let scales = weights[path + ".scales"],
      (spec.mode == .mxfp4 && spec.bits == packedBits && spec.groupSize == blockSize
        && scales.dtype == .uint8)
        || (spec.mode == .affine
          && ((lowestBits...highestBits).contains(spec.bits) || spec.bits == affineBits)
          && [blockSize, affineGroup, maximumGroup].contains(spec.groupSize)
          && [.float16, .float32, .bfloat16].contains(scales.dtype)),
      parameter.dim(-1).isMultiple(of: spec.groupSize),
      value.shape == prefix + [parameter.dim(-1) * spec.bits / blockSize],
      scales.shape == prefix + [parameter.dim(-1) / spec.groupSize]
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the packed projection \(name).")
    }
    expected.insert(path + ".scales")
    if spec.mode == .affine {
      guard let biases = weights[path + ".biases"], biases.shape == scales.shape,
        biases.dtype == scales.dtype
      else {
        throw ModelFactoryError.invalidConfiguration("Check affine biases for \(name).")
      }
      expected.insert(path + ".biases")
    }
  }

  /// Restore the missing MXFP4 declarations only after checking every routed projection.
  func normalizeLegacyPro(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    guard var packing = checkpoint.perLayerQuantization,
      let global = packing.quantization, global.mode == .affine,
      global.groupSize == affineGroup, global.bits == affineBits,
      packing.perLayerQuantization.isEmpty
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Conflicting quantization settings for the original DeepSeek V4 Pro checkpoint.")
    }
    let mxfp4 = try JSONDecoder().decode(
      BaseConfiguration.Quantization.self,
      from: Data(#"{"group_size":32,"bits":4,"mode":"mxfp4"}"#.utf8))
    let config = model.config
    let weights = checkpoint.weights
    try validateDenseWeights(weights)
    var names = [String: String]()
    for layer in model.layers.indices {
      let prefix = "model.layers.\(layer)."
      for component in ["attn", "ffn"] {
        for field in ["base", "fn", "scale"] {
          let source = prefix + "hc_\(component).\(field)"
          let destination = prefix + "\(component)_hc.\(field)"
          guard weights[source]?.dtype == .float32, weights[destination] == nil else {
            throw ModelFactoryError.invalidConfiguration(
              "Check the original Pro hyper-connection tensor \(source).")
          }
          names[source] = destination
        }
      }
      for projection in ["gate_proj", "up_proj", "down_proj"] {
        let path = prefix + "ffn.switch_mlp." + projection
        let down = projection == "down_proj"
        let input = down ? config.intermediate : config.hiddenSize
        let output = down ? config.hiddenSize : config.intermediate
        guard let packed = weights[path + ".weight"], packed.dtype == .uint32,
          packed.shape == [config.experts, output, input / elementsPerWord],
          let scales = weights[path + ".scales"], scales.dtype == .uint8,
          scales.shape == [config.experts, output, input / blockSize],
          weights[path + ".biases"] == nil
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Expected stacked MXFP4 experts without biases at \(path).")
        }
        packing.perLayerQuantization[path] = .quantize(mxfp4)
      }
    }
    var result = try checkpoint.mapNames { names[$0] ?? $0 }
    result.perLayerQuantization = packing
    return result
  }

  static func validate(
    _ checkpoint: ModelCheckpoint, for network: Module, experts: Int
  ) throws -> ModelCheckpoint {
    let weights = checkpoint.weights
    var expected = Set<String>()
    for (name, parameter) in network.parameters().flattened() {
      guard let value = weights[name] else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing converted tensor \(name).")
      }
      expected.insert(name)
      if name.hasSuffix(".tid2eid") {
        guard value.shape == parameter.shape, value.dtype.isInteger else {
          throw ModelFactoryError.invalidConfiguration(
            "Check the token routes in \(name).")
        }
        let low = value.min()
        let high = value.max()
        try checkedEval(low, high)
        guard low.item(Int.self) >= 0, high.item(Int.self) < experts else {
          throw ModelFactoryError.invalidConfiguration("Invalid expert ID in \(name).")
        }
        continue
      }
      if value.dtype.isFloatingPoint {
        guard value.shape == parameter.shape,
          [.float16, .float32, .bfloat16].contains(value.dtype)
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Check the shape and precision of \(name).")
        }
        continue
      }
      try validatePacked(name, parameter: parameter, checkpoint: checkpoint, expected: &expected)
    }
    if let extra = weights.keys.first(where: { !expected.contains($0) }) {
      throw ModelFactoryError.invalidConfiguration("Unexpected checkpoint tensor \(extra).")
    }
    return checkpoint
  }
}

// MARK: - DeepseekV4Model

extension DeepseekV4Model: CheckedExpertModel {
  public var streamsExperts: Bool { expertStreaming != nil }

  public var expertReadFailed: Bool {
    guard let expertStreaming else { return false }
    return Task.isCancelled || expertStreaming.failed
  }

  public func checkExpertReads() throws { try expertStreaming?.throwIfFailed() }
}
