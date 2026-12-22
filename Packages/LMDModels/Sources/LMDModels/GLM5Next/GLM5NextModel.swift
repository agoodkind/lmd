//
//  GLM5NextModel.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDWeights
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

// MARK: - GLM5NextMLP

final class GLM5NextMLP: Module, UnaryLayer {
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "up_proj") var up: Linear
  @ModuleInfo(key: "down_proj") var down: Linear
  let limit: Float

  init(_ config: GLM5NextConfiguration.Text, width: Int) {
    limit = config.limit
    _gate.wrappedValue = Linear(config.hiddenSize, width, bias: false)
    _up.wrappedValue = Linear(config.hiddenSize, width, bias: false)
    _down.wrappedValue = Linear(width, config.hiddenSize, bias: false)
    super.init()
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    down(ExpertStream.limitedProduct(gate(x), up(x), limit: limit, precise: false))
  }
}

// MARK: - GLM5NextMoE

final class GLM5NextMoE: Module, UnaryLayer {
  let gate: GLM4MoEGate
  @ModuleInfo(key: "switch_mlp") var experts: SwitchGLU
  @ModuleInfo(key: "shared_experts") var shared: GLM5NextMLP

  init(_ settings: GLM5NextConfiguration.Text) {
    gate = GLM4MoEGate(
      hiddenSize: settings.hiddenSize,
      nRoutedExperts: settings.experts,
      topK: settings.topK,
      normTopkProb: settings.normalize,
      routedScalingFactor: settings.routeScale,
      nGroup: settings.groups,
      topkGroup: settings.selectedGroups,
      scoringFunc: settings.scoring)
    _experts.wrappedValue = SwitchGLU(
      inputDims: settings.hiddenSize,
      hiddenDims: settings.moeIntermediate,
      numExperts: settings.experts,
      activation: silu
    ) { gate, up in
      ExpertStream.limitedProduct(gate, up, limit: settings.limit, precise: false)
    }
    _shared.wrappedValue = GLM5NextMLP(settings, width: settings.moeIntermediate)
    super.init()
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let (indices, scores) = gate(x.asType(.float32))
    let rows = experts(x, indices)
    return weightedExpertSum(rows, scores).asType(x.dtype) + shared(x)
  }
}

// MARK: - GLM5NextLayer

final class GLM5NextLayer: Module {
  @ModuleInfo(key: "self_attn") var attention: Module
  let mlp: UnaryLayer
  @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
  @ModuleInfo(key: "attn_hc") var attentionMix: DeepseekV4Mix
  @ModuleInfo(key: "ffn_hc") var ffnMix: DeepseekV4Mix

  init(_ settings: GLM5NextConfiguration.Text, layer: Int) {
    _attention.wrappedValue =
      settings.layerTypes[layer] == "linear_attention"
      ? GLM5NextLinear(settings) : GLM5NextAttention(settings)
    mlp =
      layer < settings.denseLayers
      ? GLM5NextMLP(settings, width: settings.intermediate) : GLM5NextMoE(settings)
    _inputNorm.wrappedValue = RMSNorm(dimensions: settings.hiddenSize, eps: settings.epsilon)
    _postNorm.wrappedValue = RMSNorm(dimensions: settings.hiddenSize, eps: settings.epsilon)
    _attentionMix.wrappedValue = DeepseekV4Mix(settings)
    _ffnMix.wrappedValue = DeepseekV4Mix(settings)
    super.init()
  }

  func callAsFunction(_ input: MLXArray, cache: KVCache) -> MLXArray {
    let residual = attentionMix(input) { hidden in
      let x = self.inputNorm(hidden)
      if let linear = self.attention as? GLM5NextLinear,
        let state = cache as? GLM5NextLinearCache
      {
        return linear(x, cache: state)
      }
      let sparse = self.attention as? GLM5NextAttention
      let state = cache as? GLM5NextSparseCache
      precondition(
        sparse != nil && state != nil, "Create the GLM-5 Next cache with newCache(parameters:).")
      return sparse.unsafelyUnwrapped(x, cache: state.unsafelyUnwrapped)
    }
    return ffnMix(residual) { self.mlp(self.postNorm($0)) }
  }
}

// MARK: - GLM5NextText

final class GLM5NextText: Module {
  @ModuleInfo(key: "embed_tokens") var embedding: Embedding
  let layers: [GLM5NextLayer]
  let norm: RMSNorm
  let config: GLM5NextConfiguration.Text

  init(_ settings: GLM5NextConfiguration.Text) {
    config = settings
    _embedding.wrappedValue = Embedding(
      embeddingCount: settings.vocabulary, dimensions: settings.hiddenSize)
    layers = (0..<settings.layers).map { GLM5NextLayer(settings, layer: $0) }
    norm = RMSNorm(dimensions: settings.hiddenSize, eps: settings.epsilon)
    super.init()
  }

  func cache() -> [KVCache] {
    config.layerTypes.map { type -> KVCache in
      if type == "linear_attention" { return GLM5NextLinearCache() }
      return GLM5NextSparseCache()
    }
  }

  func callAsFunction(
    _ input: MLXArray, cache: [KVCache]?, embeddings: MLXArray? = nil
  ) -> MLXArray {
    let ids = input.ndim == 1 ? input.expandedDimensions(axis: 0) : input
    let (batch, count) = ids.shape2
    let states = cache.flatMap { $0.isEmpty ? nil : $0 } ?? self.cache()
    let pools = max(1, (states[0].offset + count) / config.poolSize)
    let tileLimit = 32
    let scoreLimit = 8_388_608
    let streamAxis = 2
    let tile = max(1, min(tileLimit, scoreLimit / batch / config.indexHeads / pools))
    var chunks: [MLXArray] = []
    for start in stride(from: 0, to: count, by: tile) {
      let range = start..<min(start + tile, count)
      let rows = embeddings?[0..., range] ?? embedding(ids[0..., range])
      let x = rows.expandedDimensions(axis: streamAxis)
      var hidden = broadcast(x, to: [batch, range.count, config.streams, config.hiddenSize])
      for (index, layer) in layers.enumerated() {
        hidden = layer(hidden, cache: states[index])
        // Limit the number of live FP32 recurrent update graphs during prefill.
        if range.count > 1 { asyncEval(hidden, states[index]) }
      }
      let out = norm(hidden.mean(axis: streamAxis))
      asyncEval(states)
      if tile < count { eval(out) }
      chunks.append(out)
    }
    return concatenated(chunks, axis: 1)
  }
}

// MARK: - GLM5NextModel

public final class GLM5NextModel: Module, LLMModel {
  let model: GLM5NextText
  @ModuleInfo(key: "lm_head") var lmHead: Linear
  public var maxPositionEmbeddings: Int { model.config.maxPositionEmbeddings }
  public var vocabularySize: Int { model.config.vocabulary }
  public var toolCallFormat: ToolCallFormat? { .glm4 }
  public var reasoningConfig: ReasoningConfig? { .thinkTagsWithEnableThinking }
  public var loraLayers: [Module] { model.layers }
  public var excludedCheckpointNamespaces: [String] {
    [
      "visual", "model.visual", "vision_tower", "vision_model", "mtp", "model.mtp",
      "model.language_model.layers.\(model.config.layers)",
      "model.layers.\(model.config.layers)",
    ]
  }

  public init(_ config: GLM5NextConfiguration) {
    model = GLM5NextText(config.text)
    _lmHead.wrappedValue = Linear(config.text.hiddenSize, config.text.vocabulary, bias: false)
    super.init()
  }

  private func validateCache(_ cache: [KVCache], length: Int) throws {
    let settings = model.config
    guard cache.count == settings.layers, let offset = cache.first?.offset,
      offset >= 0, offset <= Int(Int32.max) - length
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the GLM-5 Next cache count and position.")
    }
    var seen = Set<ObjectIdentifier>()
    let projections = 3
    for (index, state) in cache.enumerated() {
      guard let layer = state as? BaseKVCache, layer.offset == offset,
        seen.insert(ObjectIdentifier(layer)).inserted
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Use independent GLM-5 Next caches at the same offset.")
      }
      if settings.layerTypes[index] == "linear_attention" {
        let width = settings.linear.dimension
        let history = [1, settings.linear.kernel - 1, projections * settings.linear.heads * width]
        let matrix = [1, settings.linear.heads, width, width]
        guard let entry = layer as? GLM5NextLinearCache,
          entry.history?.shape == (offset == 0 ? nil : history),
          entry.matrix?.shape == (offset == 0 ? nil : matrix),
          offset == 0 || entry.matrix?.dtype == .float32
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Invalid GLM-5 Next linear cache at layer \(index).")
        }
      } else {
        let pools = offset / settings.poolSize
        let remainder = offset % settings.poolSize
        let tail = remainder > 0 ? [1, remainder, settings.indexDim] : nil
        guard let entry = layer as? GLM5NextSparseCache,
          entry.latent?.shape == (offset == 0 ? nil : [1, offset, settings.latentRank]),
          entry.pooled?.shape == (pools == 0 ? nil : [1, pools, settings.indexDim]),
          entry.pendingKeys?.shape == tail, entry.pendingGates?.shape == tail
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Invalid GLM-5 Next sparse cache at layer \(index).")
        }
      }
    }
  }

  private func tokenRow(_ text: LMInput.Text, cache: [KVCache]?) throws -> MLXArray {
    let matrix = 2
    let ids = text.tokens
    guard ids.ndim == 1 || (ids.ndim == matrix && ids.dim(0) == 1),
      ids.size > 0, ids.dtype.isInteger
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Supply one nonempty GLM-5 Next token sequence.")
    }
    var count = ids.size
    if let mask = text.mask {
      guard mask.ndim == 1 || (mask.ndim == matrix && mask.dim(0) == 1),
        mask.size == count,
        mask.dtype == .bool || mask.dtype.isInteger || mask.dtype.isFloatingPoint
      else { throw GenerateError.invalidAttentionMask("Match the GLM-5 Next token row.") }
      let values = mask.asArray(Float.self)
      count = values.prefix { $0 == 1 }.count
      guard count > 0, values.dropFirst(count).allSatisfy({ $0 == 0 }) else {
        throw GenerateError.invalidAttentionMask(
          "Use a nonempty prefix of ones followed only by zeros.")
      }
    }
    if let cache { try validateCache(cache, length: count) }
    let row = ids.ndim == 1 ? ids : ids[0]
    return count == ids.size ? row : row[..<count]
  }

  private func checkedRow(_ text: LMInput.Text, cache: [KVCache]?) throws -> MLXArray {
    let row = try tokenRow(text, cache: cache)
    let offset = cache?.first?.offset ?? 0
    guard row.size <= maxPositionEmbeddings - offset else {
      throw ModelFactoryError.invalidConfiguration(
        "The GLM-5 Next prompt exceeds the context limit.")
    }
    let low = row.min()
    let high = row.max()
    try checkedEval(low, high)
    guard low.item(Int.self) >= 0, high.item(Int.self) < vocabularySize else {
      throw ModelFactoryError.invalidConfiguration(
        "A GLM-5 Next token ID is outside the vocabulary.")
    }
    return row
  }

  public func prepare(
    _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    guard input.image == nil, input.video == nil, input.audio == nil,
      input.multimodalTokenTypes == nil
    else {
      throw ModelFactoryError.invalidConfiguration("Use GLM-5 Next with text input only.")
    }
    let row = try checkedRow(input.text, cache: cache)
    return try prepareAll(.init(tokens: row), cache: cache, state: state, prefill: prefill)
  }

  public func checkedForward(_ text: LMInput.Text, cache: [KVCache]?) throws -> MLXArray {
    let row = try checkedRow(text, cache: cache)
    let logits = lmHead(model(row, cache: cache))
    try checkedEval(logits)
    return logits
  }

  public func prepareVisualText(
    _ text: LMInput.Text,
    cache: [KVCache],
    prefill: PrefillParameters,
    merge: (inout MLXArray, [Int]) throws -> Void
  ) throws -> PrepareResult {
    let row = try checkedRow(text, cache: cache)
    let ids = row.expandedDimensions(axis: 0)
    var embeddings = model.embedding(ids)
    try merge(&embeddings, row.asArray(Int.self))
    let count = row.size
    func chunk(_ range: Range<Int>) -> MLXArray {
      model(ids[0..., range], cache: cache, embeddings: embeddings[0..., range])
    }
    let processed = try prefill.forEachChunk(total: count) { range in
      _ = chunk(range)
      asyncEval(cache)
    }
    let hidden = chunk(processed..<count)
    prefill.progress?(count, count)
    return .logits(LMOutput(logits: lmHead(hidden[0..., (-1)..., 0...])))
  }

  // The nonthrowing model entry points require a prepared row or a valid decode token.
  private func forward(_ text: LMInput.Text, cache: [KVCache]?) -> MLXArray {
    let validated = Result { try tokenRow(text, cache: cache) }
    let row: MLXArray? =
      switch validated {
      case .success(let values): values
      case .failure: nil
      }
    precondition(row != nil, "Invalid GLM-5 Next input. \(validated)")
    return model(row.unsafelyUnwrapped, cache: cache)
  }

  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    lmHead(forward(.init(tokens: inputs), cache: cache))
  }

  public func callAsFunction(
    _ input: LMInput.Text, cache: [KVCache]?, state _: LMOutput.State?
  ) -> LMOutput {
    LMOutput(logits: lmHead(forward(input, cache: cache)))
  }

  public func nextTokenLogits(
    _ input: LMInput.Text, cache: [KVCache]?, state _: LMOutput.State?
  ) -> LMOutput {
    LMOutput(logits: lmHead(forward(input, cache: cache)[0..., (-1)..., 0...]))
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    guard parameters?.maxKVSize == nil, parameters?.kvBits == nil,
      parameters?.kvScheme == nil, parameters?.kvCache == nil,
      parameters?.attentionFormat == nil, parameters?.recurrentState != .bf16
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use native GLM-5 Next latent attention and FP32 recurrent state.")
    }
    return model.cache()
  }
}
