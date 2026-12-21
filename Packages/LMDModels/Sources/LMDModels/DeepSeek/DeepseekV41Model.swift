//
//  DeepseekV41Model.swift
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

public final class DeepseekV41Model: Module, LLMModel, LLMDirectoryPreparing {
  let config: DeepseekV41Configuration.Text
  @ModuleInfo var embed: Embedding
  let layers: [DeepseekV41Layer]
  let norm: RMSNorm
  @ModuleInfo var head: Linear
  private var hasher: DeepseekV41Hash?

  public var vocabularySize: Int { config.vocabulary }
  public var maxPositionEmbeddings: Int { config.maxPositionEmbeddings }
  public var loraLayers: [Module] { layers }
  public var excludedCheckpointNamespaces: [String] {
    ["vision", "aligner", "image_start", "image_newline", "image_end", "mtp"]
  }

  init(_ configuration: DeepseekV41Configuration) {
    let settings = configuration.text
    config = settings
    _embed.wrappedValue = Embedding(
      embeddingCount: settings.vocabulary, dimensions: settings.hiddenSize)
    layers = (0..<settings.layers).map { DeepseekV41Layer(settings, layer: $0) }
    norm = RMSNorm(dimensions: settings.hiddenSize, eps: settings.epsilon)
    _head.wrappedValue = Linear(settings.hiddenSize, settings.vocabulary, bias: false)
    super.init()
  }

  public func prepareModelDirectory(_ directory: URL) throws {
    guard !config.engramLayers.isEmpty else { return }
    let file = directory.appendingPathComponent("engram_token_map.json")
    let map = try JSONDecoder().decode([Int].self, from: Data(contentsOf: file))
    hasher = try DeepseekV41Hash(config, tokenMap: map)
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    guard parameters?.maxKVSize == nil, parameters?.kvBits == nil,
      parameters?.kvScheme == nil, parameters?.kvCache == nil,
      parameters?.attentionFormat == nil
    else {
      throw ModelFactoryError.invalidConfiguration(
        "DeepSeek V4.1 requires model-managed shared attention history.")
    }
    guard config.engramLayers.isEmpty || hasher != nil else {
      throw ModelFactoryError.invalidConfiguration(
        "Load the V4.1 Engram token map before generation.")
    }
    return layers.map { _ in DeepseekV41Cache() }
  }

  private func hidden(
    _ inputs: MLXArray, cache: [KVCache]?, embeddings: MLXArray? = nil
  ) -> MLXArray {
    let ids = inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs
    let (batch, count) = ids.shape2
    let storage: [DeepseekV41Cache]
    if let cache, !cache.isEmpty {
      storage = requiredDeepseekLayer(cache as? [DeepseekV41Cache])
      precondition(
        storage.count == layers.count && storage.allSatisfy { $0.offset == storage[0].offset },
        "Use matching caches from DeepseekV41Model.newCache.")
    } else {
      storage = layers.map { _ in DeepseekV41Cache() }
    }
    let streamAxis = 2
    let end = storage[0].offset + count
    let maxTokens = 32
    let maxElements = 8_388_608
    let tile = max(1, min(maxTokens, maxElements / batch / config.indexHeads / end))
    var chunks: [MLXArray] = []
    for start in stride(from: 0, to: count, by: tile) {
      let range = start..<min(count, start + tile)
      let tokens = ids[0..., range]
      let hashes = hasher?.lookup(tokens, history: &storage[0].history)
      let size = [batch, tokens.dim(1), config.streams]
      let features = embeddings?[0..., range, 0...] ?? embed(tokens)
      var streams = broadcast(
        features.expandedDimensions(axis: streamAxis), to: size + [config.hiddenSize])
      let initial = (MLXArray(0..<config.streams) .== 0).asType(.float32)
      var pre = broadcast(initial, to: size)
      let shared = DeepseekV41Shared()
      for (index, layer) in layers.enumerated() {
        if let engram = layer.engram {
          streams = engram(streams, ids: requiredDeepseekLayer(hashes?[index]))
        }
        (streams, pre) = layer(
          streams, previous: pre, tokens: tokens, cache: storage[index], shared: shared)
      }
      let out = norm(DeepseekV4Mix.collapse(streams, with: pre))
      asyncEval(storage)
      if count > tile { eval(out) }
      chunks.append(out)
    }
    return concatenated(chunks, axis: 1)
  }

  func prepareVision(
    _ ids: MLXArray,
    cache: [KVCache],
    prefill: PrefillParameters,
    replace: (MLXArray) throws -> MLXArray
  ) throws -> PrepareResult {
    let batchRank = 2
    guard ids.ndim == batchRank, ids.dim(0) == 1, ids.dim(1) > 0 else {
      throw ModelFactoryError.invalidConfiguration("Use one unpadded DeepSeek V4.1 prompt.")
    }
    let embeddings = try replace(embed(ids))
    guard embeddings.shape == [1, ids.dim(1), config.hiddenSize] else {
      throw ModelFactoryError.invalidConfiguration(
        "Match DeepSeek V4.1 visual embeddings to the prepared prompt.")
    }
    func chunk(_ range: Range<Int>) -> MLXArray {
      hidden(ids[0..., range], cache: cache, embeddings: embeddings[0..., range, 0...])
    }
    let count = ids.dim(1)
    let processed = try prefill.forEachChunk(total: count) { range in
      // Evaluate each chunk's output before releasing its temporary buffers.
      eval(chunk(range), cache)
    }
    let output = chunk(processed..<count)
    prefill.progress?(count, count)
    return .logits(LMOutput(logits: head(output[0..., (-1)..., 0...])))
  }

  public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    head(hidden(inputs, cache: cache))
  }

  public func nextTokenLogits(
    _ input: LMInput.Text, cache: [KVCache]?, state _: LMOutput.State?
  ) -> LMOutput {
    LMOutput(logits: head(hidden(input.tokens, cache: cache)[0..., (-1)..., 0...]))
  }

  private static let projections = [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")]

  private static func convertedName(_ key: String) -> String? {
    if key.hasSuffix(".ffn.gate.bias_vl") { return nil }
    var name =
      key
      .replacingOccurrences(of: ".attn.compressor.", with: ".compressor.")
      .replacingOccurrences(of: ".attn.indexer.", with: ".indexer.")
      .replacingOccurrences(of: ".ffn.gate.bias", with: ".ffn.gate.e_score_correction_bias")
      .replacingOccurrences(of: ".hc_attn_", with: ".attn_hc.")
      .replacingOccurrences(of: ".hc_ffn_", with: ".ffn_hc.")
    for (source, target) in projections {
      name = name.replacingOccurrences(
        of: ".shared_experts.\(source)", with: ".shared_experts.\(target)")
    }
    return name
  }

  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    guard config.engramLayers.isEmpty || hasher != nil else {
      throw ModelFactoryError.invalidConfiguration(
        "Supply engram_token_map.json with this checkpoint.")
    }
    let matrixRank = 2
    var result = try checkpoint.mapNames(Self.convertedName)
    for layer in layers.indices {
      let prefix = "layers.\(layer)"
      try config.groupOutput(in: &result, layer: prefix)
      for (from, to) in Self.projections {
        let root = prefix + ".ffn.experts."
        let path = prefix + ".ffn.switch_mlp." + to
        for suffix in ["weight", "scales", "biases"] {
          let name = path + "." + suffix
          guard result.weights[root + "0." + from + "." + suffix] != nil else { continue }
          guard result.weights[name] == nil else {
            throw ModelFactoryError.invalidConfiguration(
              "Duplicate V4.1 experts at \(name).")
          }
          var pieces: [MLXArray] = []
          for expert in 0..<config.experts {
            let projection = "\(root)\(expert).\(from)"
            let key = projection + "." + suffix
            guard let value = result.weights.removeValue(forKey: key), value.ndim == matrixRank,
              pieces.first.map({ $0.dtype == value.dtype && $0.shape == value.shape })
                ?? true,
              result.perLayerQuantization?.quantization(layer: projection)
                == result.perLayerQuantization?.quantization(layer: path)
            else {
              throw ModelFactoryError.invalidConfiguration(
                "Check the expert projection \(key).")
            }
            pieces.append(value)
          }
          result.weights[name] = stacked(pieces)
        }
      }
    }
    for name in result.weights.keys where name.hasSuffix(".scales") {
      let path = String(name.dropLast(".scales".count))
      guard result.perLayerQuantization?.quantization(layer: path)?.mode == .affine else {
        throw ModelFactoryError.invalidConfiguration(
          "Use affine V4.1 projections at \(path).")
      }
    }
    return try DeepseekV4Model.validate(result, for: self, experts: config.experts)
  }
}
