//
//  Qwen2CodeEmbedding.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXEmbedders
import MLXLLM
import MLXLMCommon
import MLXNN

private let log = AppLogger.logger(category: "Qwen2CodeEmbedding")

private struct Qwen2CodeEmbeddingMetadata: Decodable {
  let vocabularySize: Int
  let limit: Int

  enum CodingKeys: String, CodingKey {
    case vocabularySize = "vocab_size"
    case limit = "max_position_embeddings"
  }
}

// MARK: - Qwen2CodeEmbedding

/// The embedding model uses causal Qwen2 without the vocabulary projection.
final class Qwen2CodeEmbedding: Module, EmbeddingModel {
  static func register() async {
    await EmbedderTypeRegistry.shared.registerModelType("qwen2") { data in
      let decoder = JSONDecoder.json5()
      let metadata = try decoder.decode(Qwen2CodeEmbeddingMetadata.self, from: data)
      return Qwen2CodeEmbedding(
        try decoder.decode(Qwen2Configuration.self, from: data),
        vocabularySize: metadata.vocabularySize,
        limit: metadata.limit)
    }
    log.debug("embedding.registered type=qwen2")
  }

  private let model: Qwen2ModelInner
  let vocabularySize: Int
  let maxPositionEmbeddings: Int?
  let poolingStrategy: Pooling.Strategy? = .last

  init(_ config: Qwen2Configuration, vocabularySize: Int, limit: Int) {
    self.model = Qwen2ModelInner(config)
    self.vocabularySize = vocabularySize
    self.maxPositionEmbeddings = limit
  }

  func callAsFunction(
    _ inputs: MLXArray,
    positionIds _: MLXArray?,
    tokenTypeIds _: MLXArray?,
    attentionMask _: MLXArray?
  ) -> EmbeddingModelOutput {
    // The embedding host pads on the right. Causal attention already excludes
    // those positions from every real token.
    EmbeddingModelOutput(hiddenStates: model(inputs))
  }

  func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
    var result: [String: MLXArray] = [:]
    for (key, value) in weights {
      // The embedding model does not contain a language head or stored rotary frequencies.
      if key.split(separator: ".").contains("lm_head") { continue }
      if key.contains("self_attn.rotary_emb.inv_freq") { continue }
      result[key.hasPrefix("model.") ? key : "model." + key] = value
    }
    return result
  }
}
