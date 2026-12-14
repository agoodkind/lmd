//
//  LlamaPartition.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import SwiftLMCore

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
    private let partition: LlamaPartition
    private var model: Decoder
    private let digest: Data
    private var position = 0
    private var transfer: LlamaPartitionCache?
    private var restoring = false
    public let stopTokens: Set<Int32>
    public var contextLength: Int { model.config.maxPositionEmbeddings }
    public var vocabularySize: Int { model.config.vocabSize }

    public init(
      partition: LlamaPartition,
      configuration: Data,
      weights: [String: MLXArray],
      generationConfiguration: Data? = nil
    ) throws {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let config = try decoder.decode(Configuration.self, from: configuration)
      try config.validate()
      guard partition.start >= 0, partition.start < partition.end,
        partition.end <= partition.layerCount, partition.layerCount == config.numHiddenLayers
      else {
        throw InvalidInput("Match the planned layer ranges to num_hidden_layers in config.json.")
      }
      let generation = try generationConfiguration.map { data in
        try decoder.decode(GenerationConfig.self, from: data)
      }
      stopTokens = generation?.eosTokenId?.ids ?? config.eosTokenId?.ids ?? []
      guard stopTokens.allSatisfy({ $0 >= 0 && $0 < config.vocabSize }) else {
        throw InvalidInput("The model declares a stop token outside its vocabulary.")
      }
      self.partition = partition
      digest = Data(SHA256.hash(data: configuration))
      model = try Decoder(
        config: config, configuration: configuration, weights: weights, partition: partition)
    }

    /// Supply the prompt at position zero, then one new token at each successive position.
    public func forward(_ input: Payload, position: Int) throws -> Payload {
      let signposter = AppLogger.signposter()
      let interval = signposter.beginInterval("LlamaPartition", id: signposter.makeSignpostID())
      defer { signposter.endInterval("LlamaPartition", interval) }
      let embedded = try model.embed(input, start: partition.start, digest: digest)
      try validate(position: position, length: embedded.dim(1))
      let hidden = evaluateLayers(embedded)
      if partition.end == partition.layerCount {
        return .logits(try model.logits(hidden))
      }
      // Float32 preserves every value of the supported activation types across workers.
      let data = hidden.asType(.float32).asData().data
      return .activations(
        data: data,
        nextLayer: partition.end,
        configurationHash: digest,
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
      let signposter = AppLogger.signposter()
      let interval = signposter.beginInterval("LlamaTensorStep", id: signposter.makeSignpostID())
      defer { signposter.endInterval("LlamaTensorStep", interval) }
      try validate(position: position, length: length)
      let input: MLXArray
      if partition.start == 0 {
        guard let tokens, tokens.count == length else {
          throw InvalidInput("Supply one token ID per input position on the first partition.")
        }
        input = try model.embed(.tokens(tokens), start: partition.start, digest: digest)
      } else {
        guard tokens == nil else { throw InvalidInput("Only the first partition takes tokens.") }
        let shape = [1, length, model.config.hiddenSize]
        input = try receive(shape)
        guard input.shape == shape else { throw InvalidInput("Invalid activation dimensions.") }
        _ = try LlamaPartitionCache.Precision(input.dtype)
      }
      let hidden = evaluateLayers(input)
      if partition.end == partition.layerCount { return try model.logits(hidden) }
      try checkedEval(hidden)
      try send(hidden)
      return nil
    }

    private func validate(position: Int, length: Int) throws {
      guard !restoring, position == self.position else {
        throw InvalidInput("The requested position does not match the cached sequence length.")
      }
      guard length > 0, position == 0 || length == 1, length <= contextLength - position else {
        throw InvalidInput("Supply one token after the prompt and stay within the model context.")
      }
    }

    private func evaluateLayers(_ input: MLXArray) -> MLXArray {
      var hidden = input
      for layer in model.layers {
        hidden = model.block(hidden, layer: layer)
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
        let dtype = model.layers.first?.inputNorm.dtype,
        model.weights.values.allSatisfy({ $0.dtype == .uint32 || $0.dtype == dtype })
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
        dtype: dtype
      )
      if let decodeSteps {
        guard partition.layers == 0..<partition.layerCount, decodeSteps > 0 else {
          throw InvalidInput("Local decode requires all layers and at least one decode step.")
        }
        let positions = promptLength + min(contextLength - promptLength, decodeSteps)
        try layout.validateBudget(
          available: partition.availableBytes,
          weights: model.weights,
          positions: positions,
          step: KVCacheSimple().step
        )
        restoring = true
      }
      transfer = layout
      return layout
    }

    public func exportCache(layer: Int) throws -> (keys: Data, values: Data) {
      guard let transfer, partition.layers.contains(layer), transfer.offset == position,
        let cache = model.caches[layer], cache.offset == position
      else { throw InvalidInput("Missing prompt cache for layer \(layer).") }
      let tensors = cache.state
      let pairCount = 2
      guard tensors.count == pairCount,
        tensors.allSatisfy({ tensor in
          tensor.shape == transfer.shape && tensor.dtype == transfer.precision.dtype
            && tensor.nbytes == transfer.tensorBytes
        })
      else { throw InvalidInput("Invalid attention cache dimensions in layer \(layer).") }
      return (tensors[0].asData().data, tensors[1].asData().data)
    }

    public func restoreCache(
      _ header: LlamaPartitionCache.Header, keys: Data, values: Data
    ) throws {
      guard restoring, let transfer, position == 0 else {
        throw InvalidInput("This session cannot accept a prompt cache.")
      }
      try transfer.validate(header, layer: model.caches.count)
      guard keys.count == transfer.tensorBytes, values.count == transfer.tensorBytes else {
        throw InvalidInput("The attention cache payload does not match its dimensions.")
      }
      let cache = KVCacheSimple()
      let dtype = transfer.precision.dtype
      let history = cache.update(
        keys: MLXArray(keys, transfer.shape, dtype: dtype),
        values: MLXArray(values, transfer.shape, dtype: dtype)
      )
      MLX.eval(history.0, history.1)
      guard cache.offset == transfer.offset else {
        throw InvalidInput("The restored cache offset does not match the prompt.")
      }
      model.caches[header.layer] = cache
      if model.caches.count == partition.layerCount {
        position = transfer.offset
        restoring = false
      }
    }
  }

  private struct GenerationConfig: Decodable {
    let eosTokenId: StopTokens?
  }

  private struct StopTokens: Decodable {
    let ids: Set<Int32>

    init(from decoder: Swift.Decoder) throws {
      let value = try JSONValue(from: decoder)
      if case .int(let number) = value, let id = Int32(exactly: number) {
        ids = [id]
      } else {
        ids = try decoder.singleValueContainer().decode(Set<Int32>.self)
      }
    }
  }

  private struct Configuration: Decodable {
    struct Unsupported: Decodable {}

    struct Disabled: Decodable {
      init(from decoder: Swift.Decoder) throws {
        let value = try decoder.singleValueContainer()
        if try value.decode(Bool.self) {
          throw InvalidInput("Use full attention without MLP bias or traditional RoPE.")
        }
      }
    }

    let modelType: PartitionArchitecture
    let hiddenSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let intermediateSize: Int
    let vocabSize: Int
    let eosTokenId: StopTokens?
    let maxPositionEmbeddings: Int
    let rmsNormEps: Float
    let ropeTheta: Float
    let tieWordEmbeddings: Bool
    let hiddenAct: String?
    let attentionBias: JSONValue?
    let useSlidingWindow: Disabled?
    let mlpBias: Disabled?
    let ropeTraditional: Disabled?
    let ropeScaling: Unsupported?
    let ropeParameters: Unsupported?
    let headDim: Int?

    var headWidth: Int { hiddenSize / numAttentionHeads }

    func validate() throws {
      let qwen = modelType == .qwen2
      guard hiddenAct == "silu" || (qwen && hiddenAct == nil),
        attentionBias == nil || attentionBias == .bool(qwen),
        ropeScaling == nil, ropeParameters == nil
      else {
        throw InvalidInput(
          "Use SiLU, unscaled RoPE and full attention. Only Qwen2 requires Q/K/V biases.")
      }
      let dimensions = [
        hiddenSize, numAttentionHeads, numKeyValueHeads, intermediateSize, vocabSize,
        maxPositionEmbeddings,
      ]
      let rotaryPairSize = 2
      guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
        hiddenSize.isMultiple(of: numAttentionHeads),
        numAttentionHeads.isMultiple(of: numKeyValueHeads),
        headWidth.isMultiple(of: rotaryPairSize), headDim == nil || headDim == headWidth,
        rmsNormEps > 0, ropeTheta > 0
      else { throw InvalidInput("Check the model dimensions, rms_norm_eps and rope_theta.") }
    }
  }

}

// MARK: - LlamaPartition

extension LlamaPartition {
  private struct Decoder {
    let config: Configuration
    let weights: [String: MLXArray]
    let layers: [LlamaPartitionWeights.Layer]
    let embedding: LlamaPartitionWeights.Matrix?
    let norm: MLXArray?
    let head: LlamaPartitionWeights.Matrix?
    var caches: [Int: KVCacheSimple] = [:]

    init(
      config: Configuration,
      configuration: Data,
      weights: [String: MLXArray],
      partition: LlamaPartition
    ) throws {
      self.config = config
      var reader = try LlamaPartitionWeights(
        source: weights,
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
      let kvWidth = config.numKeyValueHeads * config.headWidth
      layers = try partition.layers.map { index in
        try reader.layer(index, width: width, kvWidth: kvWidth, inner: config.intermediateSize)
      }
      if partition.end == partition.layerCount {
        norm = try reader.norm("model.norm", width)
        let name = config.tieWordEmbeddings ? embeddingName : "lm_head"
        head = try reader.matrix(name, config.vocabSize, width)
      } else {
        norm = nil
        head = nil
      }
      self.weights = reader.selected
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
          length > 0, length <= config.maxPositionEmbeddings,
          let layer = layers.first
        else {
          throw InvalidInput("Check the activation shape, layer range and model configuration.")
        }
        let dtype = precision?.dtype ?? layer.inputNorm.dtype
        return MLXArray(data, [1, length, width], type: Float.self).asType(dtype)
      default:
        throw InvalidInput(
          "Only the first partition accepts token IDs. Later partitions require activations.")
      }
    }

    mutating func block(_ hidden: MLXArray, layer: LlamaPartitionWeights.Layer) -> MLXArray {
      let input = MLXFast.rmsNorm(hidden, weight: layer.inputNorm, eps: config.rmsNormEps)
      let cache = caches[layer.index] ?? KVCacheSimple()
      caches[layer.index] = cache
      let residual = hidden + attention(input, layer: layer, cache: cache)
      let state = MLXFast.rmsNorm(residual, weight: layer.postNorm, eps: config.rmsNormEps)
      return residual + layer.down(silu(layer.gate(state)) * layer.up(state))
    }

    func attention(_ input: MLXArray, layer: LlamaPartitionWeights.Layer, cache: KVCacheSimple)
      -> MLXArray
    {
      let length = input.dim(1)
      let width = config.hiddenSize
      let heads = config.numAttentionHeads
      let groups = config.numKeyValueHeads
      let size = config.headWidth
      let theta = config.ropeTheta
      let headsAxis = 2
      let offset = cache.offset

      func project(_ matrix: LlamaPartitionWeights.Matrix, heads: Int) -> MLXArray {
        matrix(input).reshaped(1, length, heads, size).swappedAxes(1, headsAxis)
      }
      func rotate(_ value: MLXArray) -> MLXArray {
        MLXFast.RoPE(
          value, dimensions: size, traditional: false, base: theta, scale: 1, offset: offset)
      }

      let queries = project(layer.query, heads: heads)
      let keys = project(layer.key, heads: groups)
      let values = project(layer.value, heads: groups)
      let history = cache.update(keys: rotate(keys), values: values)
      let attended = MLXFast.scaledDotProductAttention(
        queries: rotate(queries),
        keys: history.0,
        values: history.1,
        scale: 1 / sqrt(Float(size)),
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
