//
//  ModernBert.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXEmbedders
import MLXLMCommon
import MLXNN

public enum ModernBert {
  public static func registerModelType() async {
    await EmbedderTypeRegistry.shared.registerModelType("modernbert") { data in
      try createModernBertModel(configuration: data)
    }
  }
}

private func createModernBertModel(configuration data: Data) throws -> any EmbeddingModel {
  let config = try JSONDecoder.json5().decode(ModernBertConfiguration.self, from: data)
  if config.bert.isSequenceClassification {
    return ModernBertReranker(config)
  }
  return ModernBertModel(config)
}

// MARK: - ModernBertConfiguration

private struct ModernBertConfiguration: Decodable {
  enum Attention: String, Decodable {
    case global = "full_attention"
    case local = "sliding_attention"
  }

  enum Activation: String, Decodable {
    case gelu, silu, relu

    func apply(_ input: MLXArray) -> MLXArray {
      switch self {
      case .gelu: MLXNN.gelu(input)
      case .silu: MLXNN.silu(input)
      case .relu: MLXNN.relu(input)
      }
    }
  }

  private struct RotaryParameters: Decodable {
    let type: String?
    let theta: Float?

    enum CodingKeys: String, CodingKey {
      case type = "rope_type"
      case theta = "rope_theta"
    }
  }

  private static let defaultWindow = 128
  private static let defaultGlobalInterval = 3
  private static let globalBase: Float = 160_000
  private static let localBase: Float = 10_000
  private static let defaultEpsilon: Float = 1e-5

  let bert: BertConfiguration
  let layers: [Attention]
  let halfWindow: Int
  let globalTheta: Float
  let localTheta: Float
  let epsilon: Float
  let normBias: Bool
  let attentionBias: Bool
  let mlpBias: Bool
  let classifierBias: Bool
  let activation: Activation
  let classifierActivation: Activation
  let pooling: Pooling.Strategy

  enum CodingKeys: String, CodingKey {
    case localAttention = "local_attention"
    case globalInterval = "global_attn_every_n_layers"
    case layers = "layer_types"
    case globalTheta = "global_rope_theta"
    case localTheta = "local_rope_theta"
    case rope = "rope_parameters"
    case epsilon = "norm_eps"
    case normBias = "norm_bias"
    case attentionBias = "attention_bias"
    case mlpBias = "mlp_bias"
    case classifierBias = "classifier_bias"
    case activation = "hidden_activation"
    case classifierActivation = "classifier_activation"
    case pooling = "classifier_pooling"
  }

  private static func validatedBert(_ decoder: Decoder) throws -> BertConfiguration {
    let pair = 2
    let common = try BertConfiguration(from: decoder)
    let shape = try decoder.container(keyedBy: BertConfiguration.BertCodingKeys.self)
    let metadata = try decoder.container(keyedBy: BertConfiguration.CodingKeys.self)
    guard shape.contains(.embedDim), shape.contains(.numHeads), shape.contains(.interDim),
      shape.contains(.numLayers), metadata.contains(.vocabularySize),
      common.embedDim > 0, common.numHeads > 0, common.embedDim.isMultiple(of: common.numHeads),
      (common.embedDim / common.numHeads).isMultiple(of: pair), common.interDim > 0,
      common.numLayers > 0, common.vocabularySize > 0, common.maxPositionEmbeddings > 0,
      common.numLabels > 0, (0..<common.vocabularySize).contains(common.padTokenID)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "ModernBERT requires valid encoder dimensions, even attention head width and a valid padding ID."
      )
    }
    return common
  }

  init(from decoder: Decoder) throws {
    let common = try Self.validatedBert(decoder)
    bert = common
    let values = try decoder.container(keyedBy: CodingKeys.self)
    let window = try values.decodeIfPresent(Int.self, forKey: .localAttention) ?? Self.defaultWindow
    let interval =
      try values.decodeIfPresent(Int.self, forKey: .globalInterval) ?? Self.defaultGlobalInterval
    guard window > 0, interval > 0 else {
      throw ModelFactoryError.invalidConfiguration(
        "ModernBERT requires positive local_attention and global_attn_every_n_layers.")
    }
    let sides = 2
    halfWindow = window / sides
    layers =
      try values.decodeIfPresent([Attention].self, forKey: .layers)
      ?? (0..<common.numLayers).map { $0.isMultiple(of: interval) ? .global : .local }
    guard layers.count == common.numLayers else {
      throw ModelFactoryError.invalidConfiguration(
        "ModernBERT requires one attention type per layer.")
    }
    let rope = try values.decodeIfPresent([String: RotaryParameters?].self, forKey: .rope)
    func theta(_ kind: Attention, key: CodingKeys, standard: Float) throws -> Float {
      let parameters = rope?[kind.rawValue, default: nil]
      let value =
        try parameters?.theta ?? values.decodeIfPresent(Float.self, forKey: key) ?? standard
      guard (parameters?.type ?? "default") == "default", value.isFinite, value > 0
      else {
        throw ModelFactoryError.invalidConfiguration(
          "ModernBERT requires default RoPE with a finite positive base.")
      }
      return value
    }
    globalTheta = try theta(.global, key: .globalTheta, standard: Self.globalBase)
    localTheta = try theta(.local, key: .localTheta, standard: Self.localBase)
    epsilon = try values.decodeIfPresent(Float.self, forKey: .epsilon) ?? Self.defaultEpsilon
    guard epsilon.isFinite, epsilon > 0 else {
      throw ModelFactoryError.invalidConfiguration("ModernBERT requires positive norm_eps.")
    }
    normBias = try values.decodeIfPresent(Bool.self, forKey: .normBias) ?? false
    attentionBias = try values.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
    mlpBias = try values.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
    classifierBias = try values.decodeIfPresent(Bool.self, forKey: .classifierBias) ?? false
    activation = try values.decodeIfPresent(Activation.self, forKey: .activation) ?? .gelu
    classifierActivation =
      try values.decodeIfPresent(Activation.self, forKey: .classifierActivation) ?? .gelu
    switch try values.decodeIfPresent(String.self, forKey: .pooling) ?? "cls" {
    case "cls": pooling = .cls
    case "mean": pooling = .mean
    default:
      throw ModelFactoryError.invalidConfiguration(
        "ModernBERT classifier_pooling must use cls or mean.")
    }
  }

  func norm() -> LayerNorm {
    LayerNorm(dimensions: bert.embedDim, eps: epsilon, bias: normBias)
  }
}

// MARK: - ModernBertAttention

private final class ModernBertAttention: Module {
  @ModuleInfo(key: "Wqkv") var qkv: Linear
  @ModuleInfo(key: "Wo") var output: Linear
  private static let projectionCount = 3
  let heads: Int
  let width: Int
  let rotary: RoPE

  init(_ config: ModernBertConfiguration, local: Bool) {
    let size = config.bert.embedDim
    heads = config.bert.numHeads
    width = size / config.bert.numHeads
    _qkv.wrappedValue = Linear(size, Self.projectionCount * size, bias: config.attentionBias)
    _output.wrappedValue = Linear(size, size, bias: config.attentionBias)
    rotary = RoPE(dimensions: width, base: local ? config.localTheta : config.globalTheta)
  }

  func callAsFunction(
    _ x: MLXArray, positions: MLXArray?, mask: MLXFast.ScaledDotProductAttentionMaskMode
  ) -> MLXArray {
    let valueIndex = 2
    let headAxis = 2
    let batch = x.dim(0)
    let length = x.dim(1)
    let projections = qkv(x).split(parts: Self.projectionCount, axis: -1)
    func rotate(_ projection: MLXArray) -> MLXArray {
      let vector = projection.reshaped(batch, length, heads, width)
      if let positions {
        // MLX accepts one offset per batch row. Use a row for each explicit position.
        let individual = vector.reshaped(batch * length, heads, 1, width)
        let rotated = rotary(individual, offset: positions)
        return rotated.reshaped(vector.shape).swappedAxes(1, headAxis)
      }
      return rotary(vector.swappedAxes(1, headAxis))
    }
    let values = projections[valueIndex].reshaped(batch, length, heads, width).swappedAxes(
      1, headAxis)
    let attended = MLXFast.scaledDotProductAttention(
      queries: rotate(projections[0]),
      keys: rotate(projections[1]),
      values: values,
      scale: 1 / sqrt(Float(width)),
      mask: mask)
    return output(attended.swappedAxes(1, headAxis).reshaped(x.shape))
  }
}

// MARK: - ModernBertMLP

private final class ModernBertMLP: Module {
  @ModuleInfo(key: "Wi") var input: Linear
  @ModuleInfo(key: "Wo") var output: Linear
  let activation: ModernBertConfiguration.Activation

  init(_ config: ModernBertConfiguration) {
    let branches = 2
    _input.wrappedValue = Linear(
      config.bert.embedDim, config.bert.interDim * branches, bias: config.mlpBias)
    _output.wrappedValue = Linear(
      config.bert.interDim, config.bert.embedDim, bias: config.mlpBias)
    activation = config.activation
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let (value, gate) = input(x).split(axis: -1)
    return output(activation.apply(value) * gate)
  }
}

// MARK: - ModernBertBlock

private final class ModernBertBlock: Module {
  let local: Bool
  @ModuleInfo(key: "attn_norm") var attentionNorm: LayerNorm?
  let attn: ModernBertAttention
  @ModuleInfo(key: "mlp_norm") var mlpNorm: LayerNorm
  let mlp: ModernBertMLP

  init(_ config: ModernBertConfiguration, index: Int) {
    local = config.layers[index] == .local
    _attentionNorm.wrappedValue = index == 0 ? nil : config.norm()
    attn = ModernBertAttention(config, local: local)
    _mlpNorm.wrappedValue = config.norm()
    mlp = ModernBertMLP(config)
  }

  func callAsFunction(
    _ x: MLXArray, positions: MLXArray?, mask: MLXFast.ScaledDotProductAttentionMaskMode
  ) -> MLXArray {
    let attended = x + attn(attentionNorm?(x) ?? x, positions: positions, mask: mask)
    return attended + mlp(mlpNorm(attended))
  }
}

// MARK: - ModernBertEmbeddings

private final class ModernBertEmbeddings: Module {
  @ModuleInfo(key: "tok_embeddings") var tokens: Embedding
  let norm: LayerNorm

  init(_ config: ModernBertConfiguration) {
    _tokens.wrappedValue = Embedding(
      embeddingCount: config.bert.vocabularySize, dimensions: config.bert.embedDim)
    norm = config.norm()
  }
}

// MARK: - ModernBertModel

private class ModernBertModel: Module, EmbeddingModel {
  let embeddings: ModernBertEmbeddings
  let layers: [ModernBertBlock]
  @ModuleInfo(key: "final_norm") var finalNorm: LayerNorm
  let config: ModernBertConfiguration
  var vocabularySize: Int { config.bert.vocabularySize }
  var maxPositionEmbeddings: Int? { config.bert.maxPositionEmbeddings }
  var poolingStrategy: Pooling.Strategy? { config.pooling }

  init(_ config: ModernBertConfiguration) {
    self.config = config
    embeddings = ModernBertEmbeddings(config)
    layers = config.layers.indices.map { ModernBertBlock(config, index: $0) }
    _finalNorm.wrappedValue = config.norm()
  }

  func callAsFunction(
    _ inputs: MLXArray,
    positionIds: MLXArray?,
    tokenTypeIds _: MLXArray?,
    attentionMask: MLXArray?
  ) -> EmbeddingModelOutput {
    let length = min(inputs.dim(-1), config.bert.maxPositionEmbeddings)
    func trimmed(_ input: MLXArray) -> MLXArray {
      input.reshaped(-1, input.dim(-1))[0..., 0..<length]
    }
    let ids = trimmed(inputs)
    let padding = attentionMask.map(trimmed)
    let positions = positionIds.map { offsets in
      broadcast(trimmed(offsets), to: ids.shape).asType(.int32).reshaped(-1)
    }
    let global = createBidirectionalAttentionMask(
      length: length, halfWindow: nil, paddingMask: padding)
    let local = createBidirectionalAttentionMask(
      length: length, halfWindow: config.halfWindow, paddingMask: padding)
    var hidden = embeddings.norm(embeddings.tokens(ids))
    for layer in layers {
      hidden = layer(hidden, positions: positions, mask: layer.local ? local : global)
    }
    return EmbeddingModelOutput(hiddenStates: finalNorm(hidden))
  }

  func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
    weights.reduce(into: [:]) { result, pair in
      let name =
        pair.key.hasPrefix("model.") ? String(pair.key.dropFirst("model.".count)) : pair.key
      if !config.bert.isSequenceClassification,
        name.hasPrefix("head.") || name.hasPrefix("decoder.")
      {
        return
      }
      result[name] = pair.value
    }
  }
}

// MARK: - ModernBertPredictionHead

private final class ModernBertPredictionHead: Module {
  @ModuleInfo var dense: Linear
  let norm: LayerNorm
  let activation: ModernBertConfiguration.Activation

  init(_ config: ModernBertConfiguration) {
    _dense.wrappedValue = Linear(
      config.bert.embedDim, config.bert.embedDim, bias: config.classifierBias)
    norm = config.norm()
    activation = config.classifierActivation
  }

  func callAsFunction(_ pooled: MLXArray) -> MLXArray {
    norm(activation.apply(dense(pooled)))
  }
}

// MARK: - ModernBertReranker

private final class ModernBertReranker: ModernBertModel, RerankerModel {
  let head: ModernBertPredictionHead
  @ModuleInfo var classifier: Linear
  let rerankerConfiguration: EncoderRerankerModelConfiguration

  override init(_ config: ModernBertConfiguration) {
    head = ModernBertPredictionHead(config)
    _classifier.wrappedValue = Linear(config.bert.embedDim, config.bert.numLabels, bias: true)
    rerankerConfiguration = config.bert.encoderRerankerConfiguration
    super.init(config)
  }

  func score(
    _ inputs: MLXArray,
    positionIds: MLXArray?,
    tokenTypeIds: MLXArray?,
    attentionMask: MLXArray?
  ) -> MLXArray {
    let sequence = self(
      inputs,
      positionIds: positionIds,
      tokenTypeIds: tokenTypeIds,
      attentionMask: attentionMask)
    let mask = attentionMask.map { padding in
      padding.reshaped(-1, padding.dim(-1))[
        0..., 0..<min(padding.dim(-1), config.bert.maxPositionEmbeddings)]
    }
    let pooled = Pooling(strategy: config.pooling)(sequence, mask: mask)
    return classifier(head(pooled))
  }
}
