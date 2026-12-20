//
//  FlintModel.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

private let sequenceAxis = 1
private let headAxis = 2
private let routingEpsilon = 1e-20

// RecursiveSI's Flint serving kit 0.1.4 defines the routing, sink and projection conventions.
final class FlintAttention: Module {
  @ModuleInfo(key: "q_proj") var query: Linear
  @ModuleInfo(key: "k_proj") var key: Linear
  @ModuleInfo(key: "v_proj") var value: Linear
  @ModuleInfo(key: "o_proj") var output: Linear
  @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
  @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm
  @ParameterInfo(key: "softmax_offset") var sinks: MLXArray

  private let rotary: RoPE?
  private let headDim: Int
  private let scale: Float

  init(_ config: FlintConfiguration, sliding: Bool) {
    headDim = config.headDim
    scale = 1 / sqrt(Float(config.headDim))
    let input = config.hiddenSize
    let queryWidth = config.heads * config.headDim
    let kvWidth = config.kvHeads * config.headDim
    _query.wrappedValue = Linear(input, queryWidth, bias: false)
    _key.wrappedValue = Linear(input, kvWidth, bias: false)
    _value.wrappedValue = Linear(input, kvWidth, bias: false)
    _output.wrappedValue = Linear(queryWidth, input, bias: false)
    _queryNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.epsilon)
    _keyNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.epsilon)
    _sinks.wrappedValue = MLXArray.zeros([config.heads])
    rotary =
      sliding ? RoPE(dimensions: config.headDim, traditional: false, base: config.theta) : nil
  }

  func callAsFunction(
    _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
  ) -> MLXArray {
    let batch = x.dim(0)
    let length = x.dim(1)
    func heads(_ projected: MLXArray) -> MLXArray {
      projected.reshaped(batch, length, -1, headDim)
    }
    var queries = queryNorm(heads(query(x))).swappedAxes(sequenceAxis, headAxis)
    var keys = keyNorm(heads(key(x))).swappedAxes(sequenceAxis, headAxis)
    var values = heads(value(x)).swappedAxes(sequenceAxis, headAxis)
    if let rotary {
      let position = cache?.ropeOffset
      queries = applyRotaryPosition(rotary, to: queries, offset: position)
      keys = applyRotaryPosition(rotary, to: keys, offset: position)
    }
    // The learned offset contributes to the softmax denominator without a K/V row.
    let attention: MLXArray
    if let compressed = cache as? QuantizedKVCacheProtocol {
      let packed = compressed.updateQuantized(keys: keys, values: values)
      attention = quantizedScaledDotProductAttention(
        queries: queries,
        quantizedKeys: packed.0,
        quantizedValues: packed.1,
        scale: scale,
        mask: mask,
        groupSize: compressed.groupSize,
        bits: compressed.bits,
        mode: compressed.mode,
        sinks: sinks)
    } else {
      if let cache { (keys, values) = cache.update(keys: keys, values: values) }
      attention = MLXFast.scaledDotProductAttention(
        queries: queries,
        keys: keys,
        values: values,
        scale: scale,
        mask: mask,
        sinks: sinks.asType(queries.dtype))
    }
    return output(attention.swappedAxes(sequenceAxis, headAxis).reshaped(batch, length, -1))
  }
}

// MARK: - FlintMLP

final class FlintMLP: Module, UnaryLayer {
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "down_proj") var down: Linear
  @ModuleInfo(key: "up_proj") var up: Linear

  init(dimensions: Int, hiddenDimensions: Int) {
    _gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    _down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
    _up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let gated = gate(x)
    let input = up(x)
    guard gated.dtype == input.dtype else { return down(silu(gated) * input) }
    return down(compiledSiluProduct(gated, input))
  }
}

// MARK: - FlintExperts

final class FlintExperts: Module, UnaryLayer {
  @ModuleInfo var gate: Linear
  @ParameterInfo(key: "expert_bias") var selectionBias: MLXArray
  @ModuleInfo(key: "switch_mlp") var routed: SwitchGLU
  @ModuleInfo(key: "shared_expert") var shared: FlintMLP
  private let selected: Int

  init(_ config: FlintConfiguration) {
    selected = config.selected
    _gate.wrappedValue = Linear(config.hiddenSize, config.experts, bias: false)
    _selectionBias.wrappedValue = MLXArray.zeros([config.experts])
    _routed.wrappedValue = SwitchGLU(
      inputDims: config.hiddenSize, hiddenDims: config.expertWidth, numExperts: config.experts)
    _shared.wrappedValue = FlintMLP(
      dimensions: config.hiddenSize, hiddenDimensions: config.sharedWidth)
  }

  func callAsFunction(_ input: MLXArray) -> MLXArray {
    let scores = sigmoid(gate(input).asType(.float32))
    // Bias changes the selected expert IDs. The original probabilities determine their weights.
    let ranking = scores + selectionBias.asType(.float32)
    let cutoff = ranking.dim(-1) - selected
    let ids = argPartition(ranking, kth: cutoff, axis: -1)[.ellipsis, cutoff...]
    let chosen = takeAlong(scores, ids, axis: -1)
    let weights = chosen / (chosen.sum(axis: -1, keepDims: true) + routingEpsilon)
    let values = routed(input, ids).asType(.float32)
    return weightedExpertSum(values, weights).asType(input.dtype) + shared(input)
  }
}

// MARK: - FlintLayer

private final class FlintLayer: Module {
  @ModuleInfo(key: "self_attn") var attention: FlintAttention
  @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
  let mlp: any UnaryLayer

  init(_ config: FlintConfiguration, layer: Int) {
    _attention.wrappedValue = FlintAttention(config, sliding: config.layerTypes[layer] == .sliding)
    _inputNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.epsilon)
    _postNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.epsilon)
    if config.denseLayers.contains(layer) {
      mlp = FlintMLP(dimensions: config.hiddenSize, hiddenDimensions: config.intermediateSize)
    } else {
      mlp = FlintExperts(config)
    }
  }

  func callAsFunction(
    _ input: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
  ) -> MLXArray {
    let state = input + attention(inputNorm(input), mask: mask, cache: cache)
    return state + mlp(postNorm(state))
  }
}

// MARK: - FlintDecoder

private final class FlintDecoder: Module {
  @ModuleInfo(key: "embed_tokens") var embedding: Embedding
  let layers: [FlintLayer]
  let norm: RMSNorm
  let config: FlintConfiguration

  init(_ config: FlintConfiguration) {
    self.config = config
    _embedding.wrappedValue = Embedding(
      embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
    layers = config.layerTypes.indices.map { FlintLayer(config, layer: $0) }
    norm = RMSNorm(dimensions: config.hiddenSize, eps: config.epsilon)
  }

  func callAsFunction(
    _ inputs: MLXArray, cache: [KVCache]?, capture: Set<Int> = []
  ) -> (MLXArray, [Int: MLXArray]) {
    var hidden = embedding(inputs)
    var captured: [Int: MLXArray] = [:]
    // Compute each mask before any layer advances its cache.
    let full = config.layerTypes.firstIndex(of: .full).map { index in
      createAttentionMask(h: hidden, cache: cache?[index])
    }
    let local = config.layerTypes.firstIndex(of: .sliding).map { index in
      let history = cache?[index]
      let window = min(config.window, history?.maxSize ?? config.window)
      return createAttentionMask(h: hidden, cache: history, windowSize: window)
    }
    for (index, layer) in layers.enumerated() {
      let mask = config.layerTypes[index] == .sliding ? local : full
      hidden = layer(hidden, mask: mask ?? .none, cache: cache?[index])
      if capture.contains(index) { captured[index] = hidden }
    }
    return (norm(hidden), captured)
  }
}

// MARK: - FlintModel

public final class FlintModel: Module, LLMModel, KVCacheDimensionProvider,
  InputOnlyEmbeddingsProviding
{
  private let model: FlintDecoder
  @ModuleInfo(key: "lm_head") var lmHead: Linear
  public let configuration: FlintConfiguration
  public let kvHeads: [Int]
  public var vocabularySize: Int { configuration.vocabularySize }
  public var loraLayers: [Module] { model.layers }
  public var inputOnlyEmbeddings: [Embedding] { [model.embedding] }
  public var toolCallFormat: ToolCallFormat? { .glm4 }
  public var reasoningConfig: ReasoningConfig? {
    ReasoningConfig(startDelimiter: "<think>", endDelimiter: "</think>", promptStrategy: .none)
  }

  public init(_ configuration: FlintConfiguration) {
    self.configuration = configuration
    kvHeads = Array(repeating: configuration.kvHeads, count: configuration.layerCount)
    model = FlintDecoder(configuration)
    _lmHead.wrappedValue = Linear(
      configuration.hiddenSize, configuration.vocabularySize, bias: false)
  }

  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    projectLogits(model(inputs, cache: cache).0)
  }

  /// Each index refers to the output of a completed decoder layer, before the final norm.
  public func callCapturing(
    _ inputs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    model(inputs, cache: cache, capture: captureLayerIDs)
  }

  public func embedTokens(_ tokens: MLXArray) -> MLXArray { model.embedding(tokens) }

  public func projectLogits(_ hidden: MLXArray) -> MLXArray {
    lmHead(hidden.asType(.float32))
  }

  public func nextTokenLogits(
    _ input: LMInput.Text, cache: [KVCache]?, state _: LMOutput.State?
  ) -> LMOutput {
    let last = model(input.tokens, cache: cache).0[0..., (-1)..., 0...]
    return LMOutput(logits: projectLogits(last))
  }

  public func newCache(parameters: GenerateParameters? = nil) throws -> [KVCache] {
    if let parameters {
      let storage: Set<KVCacheStrategyIdentifier> = [.fullPrecision, .affine]
      let supported =
        if let configured = parameters.kvCache {
          storage.contains(configured.strategy.identifier)
        } else if let scheme = parameters.kvScheme {
          resolveAffineScheme(scheme) != nil
        } else {
          true
        }
      guard supported else {
        throw ModelFactoryError.invalidConfiguration(
          "Use native or affine KV for Flint attention sinks.")
      }
      guard parameters.activeAttention == nil, parameters.attentionFormat == nil,
        parameters.recurrentState == .fp32
      else { throw ModelFactoryError.invalidConfiguration("Unsupported Flint cache settings.") }
    }
    return try configuration.layerTypes.map { kind in
      try makeHybridAttentionKVCache(
        parameters: parameters,
        slidingWindow: configuration.window,
        usesSlidingWindow: kind == .sliding,
        start: .deferred)
    }
  }

  /// Keep rejected proposals outside the attention window until the verifier commits a prefix.
  public func speculativeCache(rewindCapacity: Int) throws -> [KVCache] {
    guard rewindCapacity >= 0, rewindCapacity <= Int(Int32.max) - configuration.window else {
      throw ModelFactoryError.invalidConfiguration("Check the Flint verification window.")
    }
    return configuration.layerTypes.map { kind -> KVCache in
      switch kind {
      case .full: KVCacheSimple()
      case .sliding: RotatingKVCache(maxSize: configuration.window, rewindCapacity: rewindCapacity)
      }
    }
  }

  public func validate(tokenizer: any Tokenizer) throws {
    let stops = ["<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>"]
    let tokenIDs = stops.compactMap { singleTokenID(for: $0, in: tokenizer) }
    guard singleTokenID(for: "<|begin_of_text|>", in: tokenizer) == configuration.bos,
      tokenizer.eosTokenId == configuration.pad, tokenIDs.first == configuration.pad,
      Set(tokenIDs).count == stops.count, Set(tokenIDs) == Set(configuration.eos)
    else { throw ModelFactoryError.invalidConfiguration("Check Flint BOS, PAD and stop tokens.") }
    let delimiters = [
      "<|system|>", "<|assistant|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
      "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
      "<tools>", "</tools>", "<tool_response>", "</tool_response>",
    ]
    for delimiter in delimiters + stops + ["<|begin_of_text|>"] {
      guard let token = singleTokenID(for: delimiter, in: tokenizer), token >= 0,
        token < vocabularySize,
        tokenizer.encode(text: delimiter, addSpecialTokens: false) == [token]
      else {
        throw ModelFactoryError.invalidConfiguration("Check Flint tokenizer marker \(delimiter).")
      }
    }
  }
}

// MARK: - Tokenizer

private func singleTokenID(for text: String, in tokenizer: any Tokenizer) -> Int? {
  if let id = tokenizer.convertTokenToId(text) {
    guard id != tokenizer.unknownTokenId else { return nil }
    return id
  }
  let encoded = tokenizer.encode(text: text, addSpecialTokens: false)
  guard encoded.count == 1, encoded[0] != tokenizer.unknownTokenId else { return nil }
  return encoded[0]
}

// MARK: - FlintModel

extension FlintModel {
  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    var prepared = try checkpoint.mapNames { source in
      let wrapper = "language_model."
      let name = source.hasPrefix(wrapper) ? String(source.dropFirst(wrapper.count)) : source
      if name.hasSuffix(".mlp.gate.expert_bias") {
        return String(name.dropLast("gate.expert_bias".count)) + "expert_bias"
      }
      return name
    }
    for layer in configuration.layerTypes.indices {
      try Task.checkCancellation()
      let prefix = "model.layers.\(layer)"
      guard let sinks = prepared.weights["\(prefix).self_attn.softmax_offset"],
        sinks.shape == [configuration.heads], sinks.dtype.isFloatingPoint
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Expected one Flint sink per head in \(prefix).")
      }
      if configuration.denseLayers.contains(layer) { continue }
      let mlp = prefix + ".mlp"
      let bias = mlp + ".expert_bias"
      if let correction = prepared.weights[bias] {
        guard correction.shape == [configuration.experts], correction.dtype.isFloatingPoint else {
          throw ModelFactoryError.invalidConfiguration("Check the router correction in \(mlp).")
        }
      } else {
        prepared.weights[bias] = MLXArray.zeros([configuration.experts])
      }
      for projection in ["gate_proj", "up_proj", "down_proj"] {
        try stack(projection, mlp: mlp, weights: &prepared.weights)
      }
    }
    return prepared
  }

  public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
    try prepareCheckpoint(ModelCheckpoint(weights: weights)).weights
  }

  private func stack(_ projection: String, mlp: String, weights: inout [String: MLXArray]) throws {
    let native = "\(mlp).switch_mlp.\(projection).weight"
    let pieces = "\(mlp).experts."
    // MLX already handles packed SwitchGLU weights, scales and biases for native checkpoints.
    if weights[native] != nil {
      guard weights["\(pieces)0.\(projection).weight"] == nil else {
        throw ModelFactoryError.invalidConfiguration("Duplicate Flint experts for \(native).")
      }
      return
    }
    let hidden = configuration.hiddenSize
    let width = configuration.expertWidth
    let expected = projection == "down_proj" ? [hidden, width] : [width, hidden]
    var matrices: [MLXArray] = []
    for expert in 0..<configuration.experts {
      let name = "\(pieces)\(expert).\(projection).weight"
      guard let matrix = weights.removeValue(forKey: name),
        matrix.shape == expected, matrix.dtype.isFloatingPoint,
        matrices.isEmpty || matrices.first?.dtype == matrix.dtype
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing or incompatible Flint tensor \(name).")
      }
      matrices.append(matrix)
    }
    weights[native] = stacked(matrices)
  }
}
