//
//  LlamaPartition.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

private let log = AppLogger.logger(category: "LlamaPartition")

public struct LlamaPartition: Codable, Sendable {
  public enum Payload: Codable, Sendable {
    case tokens([Int32])
    case activations(
      data: Data, nextLayer: Int, configurationHash: Data,
      precision: LlamaPartitionCache.Precision? = nil)
    case logits([Float])
  }

  struct InvalidInput: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
      errorDescription = message
    }
  }

  let start: Int
  let end: Int
  let layerCount: Int
  let availableBytes: Int64

  public init(layers: Range<Int>, layerCount: Int, availableBytes: Int64) {
    start = layers.lowerBound
    end = layers.upperBound
    self.layerCount = layerCount
    self.availableBytes = availableBytes
  }

  public var layers: Range<Int> { start..<end }

  public func forward(
    _ input: Payload, configuration: Data, weights: [String: MLXArray]
  ) throws -> Payload {
    let session = try Session(partition: self, configuration: configuration, weights: weights)
    return try session.forward(input, position: 0)
  }

  public final class Session {
    public let rank: Rank
    public private(set) var position = 0
    public private(set) var promptLength = 0
    public var stopTokens: Set<Int32> { rank.stopTokens }
    public var contextLength: Int { rank.contextLength }
    public var vocabularySize: Int { rank.vocabularySize }

    private var partition: LlamaPartition { rank.partition }
    private var model: Decoder { rank.model }
    private var caches: [Int: KVCache] = [:]
    private var recurrent = RecurrentPrompts()
    private var transfer: LlamaPartitionCache?
    private var restoring = false

    public convenience init(
      partition: LlamaPartition,
      configuration: Data,
      weights: [String: MLXArray],
      generationConfiguration: Data? = nil
    ) throws {
      try self.init(
        rank: Rank(
          partition: partition,
          configuration: configuration,
          weights: weights,
          generationConfiguration: generationConfiguration))
    }

    init(rank: Rank) {
      self.rank = rank
    }

    convenience init(rank: Rank, source: Session, prefixLength: Int) throws {
      self.init(rank: rank)
      guard source.rank === rank, source.transfer == nil,
        (0...source.promptLength).contains(prefixLength), prefixLength <= contextLength
      else { throw InvalidInput("Choose a prompt prefix from this rank outside cache transfer.") }
      guard prefixLength > 0 else { return }
      let signposter = AppLogger.signposter()
      let interval = signposter.beginInterval("LlamaPrefix", id: signposter.makeSignpostID())
      defer { signposter.endInterval("LlamaPrefix", interval) }
      try recurrent.restore(
        source.recurrent, length: source.promptLength, prefix: prefixLength, caches: &caches)
      for layer in partition.layers where caches[layer] == nil {
        guard let history = source.caches[layer] as? KVCacheSimple,
          history.offset == source.position, let tensors = history.currentKeyValues()
        else { throw InvalidInput("Missing prompt cache for layer \(layer).") }
        try Task.checkCancellation()
        let copy = KVCacheSimple()
        let prefix = copy.update(
          keys: tensors.keys[.ellipsis, ..<prefixLength, 0...],
          values: tensors.values[.ellipsis, ..<prefixLength, 0...])
        try checkedEval(prefix.0, prefix.1)
        caches[layer] = copy
      }
      position = prefixLength
      promptLength = prefixLength
    }

    /// Supply the prompt at position zero, then one new token at each successive position.
    public func forward(_ input: Payload, position: Int) throws -> Payload {
      try process(input, position: position, suffix: false)
    }

    /// Continue prompt processing from a matching prefix before decoding any generated token.
    public func prefill(_ input: Payload, position: Int) throws -> Payload {
      try process(input, position: position, suffix: true)
    }

    private func process(_ input: Payload, position: Int, suffix: Bool) throws -> Payload {
      let signposter = AppLogger.signposter()
      let interval = signposter.beginInterval("LlamaPartition", id: signposter.makeSignpostID())
      defer { signposter.endInterval("LlamaPartition", interval) }
      let embedded = try model.embed(input, start: partition.start, digest: rank.digest)
      try validate(position: position, length: embedded.dim(1), suffix: suffix)
      let hidden = try evaluateLayers(embedded, prompt: position == 0 || suffix)
      if position == 0 || suffix { promptLength = self.position }
      if partition.end == partition.layerCount {
        return .logits(try model.logits(hidden))
      }
      // Float32 preserves every value of the supported activation types across workers.
      let data = hidden.asType(.float32).asData().data
      return .activations(
        data: data,
        nextLayer: partition.end,
        configurationHash: rank.digest,
        precision: try LlamaPartitionCache.Precision(hidden.dtype)
      )
    }

    /// The first partition embeds token IDs. Adjacent partitions exchange native tensors.
    public func forward(
      tokens: [Int32]?,
      length: Int,
      position: Int,
      receive: ([Int]) throws -> MLXArray,
      send: (MLXArray) throws -> Void
    ) throws -> [Float]? {
      try validate(position: position, length: length, suffix: false)
      let result = try process(
        tokens: tokens, length: length, receive: receive, send: send, prompt: position == 0)
      if position == 0 { promptLength = self.position }
      return result
    }

    /// Continue a shared prompt on ranks that exchange native activations.
    public func prefill(
      tokens: [Int32]?,
      length: Int,
      position: Int,
      receive: ([Int]) throws -> MLXArray,
      send: (MLXArray) throws -> Void
    ) throws -> [Float]? {
      try validate(position: position, length: length, suffix: true)
      let result = try process(
        tokens: tokens, length: length, receive: receive, send: send, prompt: true)
      promptLength = self.position
      return result
    }

    private func process(
      tokens: [Int32]?,
      length: Int,
      receive: ([Int]) throws -> MLXArray,
      send: (MLXArray) throws -> Void,
      prompt: Bool
    ) throws -> [Float]? {
      let signposter = AppLogger.signposter()
      let interval = signposter.beginInterval("LlamaTensorStep", id: signposter.makeSignpostID())
      defer { signposter.endInterval("LlamaTensorStep", interval) }
      let input: MLXArray
      if partition.start == 0 {
        guard let tokens, tokens.count == length else {
          throw InvalidInput("Supply one token ID per input position on the first partition.")
        }
        input = try model.embed(.tokens(tokens), start: partition.start, digest: rank.digest)
      } else {
        guard tokens == nil else { throw InvalidInput("Only the first partition takes tokens.") }
        let shape = [1, length, model.config.hiddenSize]
        input = try receive(shape)
        guard input.shape == shape else { throw InvalidInput("Invalid activation dimensions.") }
        _ = try LlamaPartitionCache.Precision(input.dtype)
      }
      let hidden = try evaluateLayers(input, prompt: prompt)
      if partition.end == partition.layerCount { return try model.logits(hidden) }
      try checkedEval(hidden)
      try send(hidden)
      return nil
    }

    private func validate(position: Int, length: Int, suffix: Bool) throws {
      guard !restoring, position == self.position else {
        throw InvalidInput("The requested position does not match the cached sequence length.")
      }
      guard length > 0, length <= contextLength - position else {
        throw InvalidInput("Supply at least one token within the model context.")
      }
      if suffix {
        guard transfer == nil, position == promptLength else {
          throw InvalidInput("Finish the prompt before decoding or transferring attention state.")
        }
      } else if position > 0, length != 1 {
        throw InvalidInput("Supply one token after the prompt.")
      }
    }

    private func evaluateLayers(_ input: MLXArray, prompt: Bool) throws -> MLXArray {
      var hidden = input
      if let hybrid = model.hybrid {
        hidden = try recurrent.forward(input, layers: hybrid, caches: &caches, prompt: prompt)
      } else {
        for layer in model.layers {
          let cache = caches[layer.index] as? KVCacheSimple ?? KVCacheSimple()
          caches[layer.index] = cache
          hidden = model.block(hidden, layer: layer, cache: cache)
        }
      }
      position += input.dim(1)
      log.debug("cluster.cache_updated position=\(self.position, privacy: .public)")
      return hidden
    }

    /// Prepare this worker to export its prompt cache or restore all layers for local decoding.
    public func prepareTransfer(
      checkpoint: Data, promptLength: Int, decodeSteps: Int?
    ) throws -> LlamaPartitionCache {
      guard position == 0, transfer == nil, promptLength > 0, promptLength <= contextLength,
        model.transferCompatible
      else {
        throw InvalidInput(
          "Cache transfer requires a fresh session, valid prompt and uniform floating precision.")
      }
      let layout = try LlamaPartitionCache(
        checkpoint: checkpoint,
        offset: promptLength,
        layers: partition.layerCount,
        heads: model.config.numKeyValueHeads,
        width: model.config.headWidth,
        dtype: model.precision,
        hybrid: model.hybrid?.text
      )
      if let decodeSteps {
        guard partition.layers == 0..<partition.layerCount, decodeSteps > 0 else {
          throw InvalidInput("Local decode requires all layers and at least one decode step.")
        }
        let positions = promptLength + min(contextLength - promptLength, decodeSteps)
        try layout.validateBudget(
          available: partition.availableBytes, weightBytes: model.weightBytes, positions: positions)
        restoring = true
      }
      transfer = layout
      return layout
    }

    public func exportCache(layer: Int) throws -> (keys: Data, values: Data) {
      guard let transfer, partition.layers.contains(layer), transfer.offset == position,
        let cache = caches[layer]
      else { throw InvalidInput("Missing prompt cache for layer \(layer).") }
      return try transfer.export(layer: layer, cache: cache)
    }

    public func restoreCache(
      _ header: LlamaPartitionCache.Header, keys: Data, values: Data
    ) throws {
      guard restoring, let transfer, position == 0 else {
        throw InvalidInput("This session cannot accept a prompt cache.")
      }
      try transfer.validate(header, layer: caches.count)
      caches[header.layer] = try transfer.restore(layer: header.layer, first: keys, second: values)
      if caches.count == partition.layerCount {
        position = transfer.offset
        promptLength = transfer.offset
        restoring = false
      }
    }
  }
}

// MARK: - LlamaPartition

extension LlamaPartition {
  struct Decoder {
    let config: Configuration
    let precision: DType
    let transferCompatible: Bool
    let weightBytes: Int64
    let hybrid: HybridLayers?
    let layers: [LlamaPartitionWeights.Layer]
    let embedding: LlamaPartitionWeights.Matrix?
    let norm: MLXArray?
    let head: LlamaPartitionWeights.Matrix?

    init(
      config: Configuration,
      configuration: Data,
      weights: [String: MLXArray],
      partition: LlamaPartition
    ) throws {
      self.config = config
      let source =
        try config.modelType == .qwen35
        ? Qwen35PartitionBlock.prepareWeights(weights, tied: config.tieWordEmbeddings) : weights
      var reader = try LlamaPartitionWeights(
        source: source,
        configuration: configuration,
        architecture: config.modelType,
        budget: partition.availableBytes)
      let width = config.hiddenSize
      let embeddingName = "model.embed_tokens"
      if partition.start == 0 {
        embedding = try reader.matrix(embeddingName, config.vocabSize, width)
      } else {
        embedding = nil
      }
      if config.modelType == .qwen35 {
        layers = []
        hybrid = try HybridLayers(
          configuration: configuration, range: partition.layers, reader: &reader)
      } else {
        hybrid = nil
        layers = try partition.layers.map { try reader.layer($0, config: config) }
      }
      if partition.end == partition.layerCount {
        norm = try reader.norm("model.norm", width)
        let name = config.tieWordEmbeddings ? embeddingName : "lm_head"
        head = try reader.matrix(name, config.vocabSize, width)
      } else {
        norm = nil
        head = nil
      }
      let inputKey = "model.layers.\(partition.start).input_layernorm.weight"
      guard let inputNorm = reader.selected[inputKey] else {
        throw InvalidInput("Missing input normalization on the first assigned layer.")
      }
      precision = inputNorm.dtype
      weightBytes = partition.availableBytes - reader.remainingBytes
      // Lazy checkpoint tensors retain their entire mapped shard until MLX evaluates them.
      try checkedEval(Array(reader.selected.values))
      transferCompatible = reader.selected.allSatisfy { name, value in
        value.dtype == .uint32 || value.dtype == inputNorm.dtype
          || name.hasSuffix(".A_log") || name.hasSuffix(".dt_bias")
      }
    }

    func embed(_ input: Payload, start: Int, digest: Data) throws -> MLXArray {
      let width = config.hiddenSize
      switch input {
      case .tokens(let ids) where start == 0:
        guard let embedding, !ids.isEmpty, ids.count <= config.maxPositionEmbeddings,
          ids.allSatisfy({ $0 >= 0 && $0 < config.vocabSize })
        else { throw InvalidInput("Check token IDs and the model's maximum sequence length.") }
        return embedding.rows(MLXArray(ids)).reshaped(1, ids.count, width)
      case let .activations(data, nextLayer, hash, precision) where start > 0:
        let stride = width * MemoryLayout<Float>.size
        let length = data.count / stride
        guard nextLayer == start, hash == digest, data.count.isMultiple(of: stride),
          length > 0, length <= config.maxPositionEmbeddings
        else {
          throw InvalidInput("Check the activation shape, layer range and model configuration.")
        }
        let dtype = precision?.dtype ?? self.precision
        return MLXArray(data, [1, length, width], type: Float.self).asType(dtype)
      default:
        throw InvalidInput(
          "Only the first partition accepts token IDs. Later partitions require activations.")
      }
    }

    func block(_ hidden: MLXArray, layer: LlamaPartitionWeights.Layer, cache: KVCacheSimple)
      -> MLXArray
    {
      let input = MLXFast.rmsNorm(hidden, weight: layer.inputNorm, eps: config.rmsNormEps)
      let residual = hidden + attention(input, layer: layer, cache: cache)
      let state = MLXFast.rmsNorm(residual, weight: layer.postNorm, eps: config.rmsNormEps)
      return residual + layer.down(silu(layer.gate(state)) * layer.up(state))
    }

    func attention(_ input: MLXArray, layer: LlamaPartitionWeights.Layer, cache: KVCacheSimple)
      -> MLXArray
    {
      let length = input.dim(1)
      let width = config.queryWidth
      let heads = config.numAttentionHeads
      let groups = config.numKeyValueHeads
      let size = config.headWidth
      let theta = config.ropeTheta
      let headsAxis = 2
      let offset = cache.offset

      func project(
        _ matrix: LlamaPartitionWeights.Matrix, heads: Int, norm: MLXArray? = nil
      ) -> MLXArray {
        var projected = matrix(input).reshaped(1, length, heads, size)
        if let norm {
          projected = MLXFast.rmsNorm(projected, weight: norm, eps: config.rmsNormEps)
        }
        return projected.swappedAxes(1, headsAxis)
      }
      func rotate(_ value: MLXArray) -> MLXArray {
        MLXFast.RoPE(
          value, dimensions: size, traditional: false, base: theta, scale: 1, offset: offset)
      }

      let queries = project(layer.query, heads: heads, norm: layer.queryNorm)
      let keys = project(layer.key, heads: groups, norm: layer.keyNorm)
      let values = project(layer.value, heads: groups)
      let history = cache.update(keys: rotate(keys), values: values)
      let inverseRoot: Float = -0.5
      let attended = MLXFast.scaledDotProductAttention(
        queries: rotate(queries),
        keys: history.0,
        values: history.1,
        scale: config.modelType == .qwen3 ? pow(Float(size), inverseRoot) : 1 / sqrt(Float(size)),
        mask: length == 1 ? .none : .causal
      )
      let context = attended.swappedAxes(1, headsAxis).reshaped(1, length, width)
      return layer.output(context)
    }

    func logits(_ hidden: MLXArray) throws -> [Float] {
      guard let norm, let head else {
        throw InvalidInput("Only the final partition can compute logits.")
      }
      let state = MLXFast.rmsNorm(hidden, weight: norm, eps: config.rmsNormEps)
      return head(state[0..., -1]).asArray(Float.self)
    }
  }
}
