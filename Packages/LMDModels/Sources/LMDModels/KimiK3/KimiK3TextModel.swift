//
//  KimiK3TextModel.swift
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

final class KimiK3TextBackbone: Module {
  @ModuleInfo(key: "embed_tokens") var embeddings: Embedding
  @ModuleInfo var layers: [KimiK3DecoderLayer]
  @ModuleInfo var norm: RMSNorm
  @ModuleInfo(key: "output_attn_res_proj") var residualProjection: Linear?
  @ModuleInfo(key: "output_attn_res_norm") var residualNorm: RMSNorm?
  let epsilon: Float

  init(_ config: KimiK3TextConfiguration) throws {
    epsilon = config.epsilon
    _embeddings.wrappedValue = Embedding(
      embeddingCount: config.vocabulary, dimensions: config.hidden)
    _layers.wrappedValue = try (0..<config.layers).map { try KimiK3DecoderLayer(config, index: $0) }
    _norm.wrappedValue = RMSNorm(dimensions: config.hidden, eps: config.epsilon)
    if config.residualBlockSize != nil {
      _residualProjection.wrappedValue = Linear(config.hidden, 1, bias: false)
      _residualNorm.wrappedValue = RMSNorm(dimensions: config.hidden, eps: config.epsilon)
    }
    super.init()
  }

  func callAsFunction(_ tokens: MLXArray, cache: [KVCache]?) -> MLXArray {
    precondition(
      cache == nil || cache?.count == layers.count, "Kimi K3 requires a cache per layer.")
    var hidden = embeddings(tokens)
    var blocks = KimiK3ResidualBlocks(epsilon: epsilon)
    for (index, layer) in layers.enumerated() {
      hidden = layer(hidden, cache: cache?[index], blocks: &blocks)
    }
    if let residualProjection, let residualNorm {
      hidden = blocks.combined(hidden, projection: residualProjection, norm: residualNorm)
    }
    return norm(hidden)
  }
}

// MARK: - KimiK3TextModel

public final class KimiK3TextModel: Module, LLMModel {
  let model: KimiK3TextBackbone
  let configuration: KimiK3TextConfiguration
  let acceptsAffine: Bool
  public var loraLayers: [Module] { model.layers }
  public var maxPositionEmbeddings: Int { configuration.maximumContext }

  @ModuleInfo(key: "lm_head") var head: Linear?

  init(_ configuration: KimiK3TextConfiguration, acceptsAffine: Bool = false) throws {
    self.configuration = configuration
    self.acceptsAffine = acceptsAffine
    self.model = try KimiK3TextBackbone(configuration)
    if !configuration.tied {
      _head.wrappedValue = Linear(configuration.hidden, configuration.vocabulary, bias: false)
    }
    super.init()
  }

  static func create(configuration data: Data) throws -> any LanguageModel {
    let (config, affine) = try checkedConfiguration(data)
    return try KimiK3TextModel(config, acceptsAffine: affine)
  }

  static func checkedConfiguration(_ data: Data) throws -> (KimiK3TextConfiguration, Bool) {
    let decoder = JSONDecoder.json5()
    let metadata = try decoder.decode(BaseConfiguration.self, from: data)
    if let settings = metadata.perLayerQuantization {
      try KimiK3Affine.validate(settings)
    }
    guard metadata.modelType == "kimi_k3" || metadata.modelType == "kimi_k31" else {
      throw ModelFactoryError.unsupportedModelType(metadata.modelType)
    }
    let decoded = try decoder.decode(KimiK3TextConfiguration.self, from: data)
    guard (metadata.modelType == "kimi_k31") == (decoded.sparseIndexer != nil) else {
      throw ModelFactoryError.invalidConfiguration(
        "Kimi K3.1 needs an indexed attention schedule. Omit that schedule for Kimi K3.")
    }
    return (decoded, metadata.perLayerQuantization != nil)
  }

  public func callAsFunction(_ tokens: MLXArray, cache: [KVCache]?) -> MLXArray {
    let hidden = model(tokens, cache: cache)
    return head.map { $0(hidden) } ?? model.embeddings.asLinear(hidden)
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    guard parameters?.maxKVSize == nil, parameters?.kvBits == nil, parameters?.kvScheme == nil,
      parameters?.kvCache == nil, parameters?.attentionFormat == nil,
      parameters?.activeAttention == nil, parameters?.recurrentState != .bf16
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use native Kimi K3 latent history and FP32 recurrent state.")
    }
    return model.layers.map { $0.makeCache() }
  }

  public func prepareCheckpoint(_ original: ModelCheckpoint) throws -> ModelCheckpoint {
    var checkpoint = try original.mapNames { key in
      let prefix = "language_model."
      let source = key.hasPrefix(prefix) ? String(key.dropFirst(prefix.count)) : key
      let name = source.replacingOccurrences(of: ".block_sparse_moe.", with: ".mlp.")
      guard !name.hasPrefix("mtp."), !name.hasPrefix("model.mtp."),
        name.hasPrefix("model.") || name.hasPrefix("lm_head.")
      else { return nil }
      if configuration.tied, name.hasPrefix("lm_head.") { return nil }
      let nestedBias = ".gate.e_score_correction_bias"
      if name.hasSuffix(".mlp" + nestedBias) {
        return String(name.dropLast(nestedBias.count)) + ".e_score_correction_bias"
      }
      let residuals = ["self_attention_res", "mlp_res", "output_attn_res"]
      for residual in residuals {
        for field in ["proj", "norm"] {
          let old = "\(residual).\(field)_weight"
          if name.hasSuffix(old) {
            return String(name.dropLast(old.count)) + "\(residual)_\(field).weight"
          }
        }
      }
      return name
    }
    let metadata = checkpoint.perLayerQuantization
    guard (metadata != nil) == acceptsAffine else {
      throw ModelFactoryError.invalidConfiguration(
        "The selected Kimi K3 loader requires matching checkpoint quantization metadata.")
    }
    if let metadata { try KimiK3Affine.validate(metadata) }
    let source = checkpoint.weights
    var weights = checkpoint.weights
    for (index, layer) in model.layers.enumerated() {
      let prefix = "model.layers.\(index)."
      try rewriteTensors(under: prefix + "self_attn.", in: &weights, using: layer.checkpointWeights)
      if let experts = layer.mlp as? KimiK3MoE {
        try rewriteTensors(under: prefix + "mlp.", in: &weights, using: experts.checkpointWeights)
      }
    }
    checkpoint.perLayerQuantization = try KimiK3Affine.canonicalSettings(
      parameters: parameters().flattened(), source: source, weights: weights, metadata: metadata)
    checkpoint.weights = weights
    return checkpoint
  }

  private func rewriteTensors(
    under prefix: String,
    in weights: inout [String: MLXArray],
    using rewrite: ([String: MLXArray]) throws -> [String: MLXArray]
  ) throws {
    let names = weights.keys.filter { $0.hasPrefix(prefix) }
    let tensors = Dictionary(
      uniqueKeysWithValues: names.compactMap { name in
        weights.removeValue(forKey: name).map { (String(name.dropFirst(prefix.count)), $0) }
      })
    for (name, value) in try rewrite(tensors) { weights[prefix + name] = value }
  }
}
