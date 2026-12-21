//
//  Siglip2TextEmbedding.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

// Copyright © 2026 MLX Swift LM Contributors.

import AppLogger
import Foundation
import LMDModels
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let log = AppLogger.logger(category: "Siglip2TextEmbedding")

struct Siglip2TextEmbedding {
  let model: Siglip2TextModel
  let tokenizer: any Tokenizer
  let pad: Int
  let eos: Int

  struct TokenizerSettings: Decodable {
    let padToken: String
  }

  init(
    configuration: ResolvedModelConfiguration,
    settings: Siglip2TextModel.Configuration,
    tokenizerLoader: any TokenizerLoader
  ) async throws {
    let directory = configuration.tokenizerDirectory
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let tokens = try decoder.decode(
      TokenizerSettings.self,
      from: Data(
        contentsOf: directory.appendingPathComponent("tokenizer_config.json")))
    let loadedTokenizer = try await tokenizerLoader.load(from: directory)
    guard let padding = loadedTokenizer.convertTokenToId(tokens.padToken),
      let endToken = loadedTokenizer.eosTokenId, padding != endToken,
      (0..<settings.vocabSize).contains(padding), (0..<settings.vocabSize).contains(endToken)
    else { throw Siglip2ImageEmbedding.Error.unsupportedCheckpoint }
    let textModel = Siglip2TextModel(settings)
    try await loadWeights(
      modelDirectory: configuration.modelDirectory,
      model: textModel,
      weightFileSelection: configuration.weightFileSelection)
    try Task.checkCancellation()
    model = textModel
    tokenizer = loadedTokenizer
    pad = padding
    eos = endToken
    log.info("siglip.text_loaded length=\(settings.length, privacy: .public)")
  }

  func encode(_ text: String, index: Int) throws -> (MLXArray, Int) {
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw Siglip2ImageEmbedding.Error.unsupportedInput
    }
    let tokens = tokenizer.encode(text: text, addSpecialTokens: false)
    let count = tokens.count + 1
    let length = model.settings.length
    guard count <= length else {
      throw EmbeddingContextExceeded(index: index, count: count, limit: length)
    }
    guard tokens.allSatisfy({ (0..<model.settings.vocabSize).contains($0) }) else {
      throw Siglip2ImageEmbedding.Error.unsupportedInput
    }
    let ids = tokens + [eos] + Array(repeating: pad, count: length - count)
    return (model(MLXArray(ids.map(Int32.init), [1, length])), count)
  }
}

// MARK: - Siglip2TextModel

final class Siglip2TextModel: Module, BaseLanguageModel {
  typealias Configuration = Siglip2Checkpoint.Text

  let settings: Configuration
  let embeddings: TextEmbeddings
  let encoder: Siglip2NaFlex.Encoder
  @ModuleInfo(key: "final_layer_norm") var norm: LayerNorm
  let head: Linear
  var excludedCheckpointNamespaces: [String] { ["vision_model", "logit_scale", "logit_bias"] }

  init(_ settings: Configuration) {
    self.settings = settings
    let config = settings.layers
    embeddings = TextEmbeddings(settings)
    encoder = Siglip2NaFlex.Encoder(config)
    _norm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    head = Linear(config.hiddenSize, settings.outputSize)
  }

  func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
    let prefix = "text_model."
    var result: [String: MLXArray] = [:]
    for (key, value) in weights {
      guard key.hasPrefix(prefix) else { throw Siglip2ImageEmbedding.Error.unsupportedCheckpoint }
      result[String(key.dropFirst(prefix.count))] = value
    }
    return result
  }

  func callAsFunction(_ ids: MLXArray) -> MLXArray {
    // The released processor uses a fixed padded row and passes no text attention mask.
    let hidden = norm(encoder(embeddings(ids)))
    return head(hidden[0, -1])
  }

  final class TextEmbeddings: Module {
    @ModuleInfo(key: "token_embedding") var token: Embedding
    @ModuleInfo(key: "position_embedding") var position: Embedding

    init(_ settings: Configuration) {
      let width = settings.layers.hiddenSize
      _token.wrappedValue = Embedding(embeddingCount: settings.vocabSize, dimensions: width)
      _position.wrappedValue = Embedding(embeddingCount: settings.length, dimensions: width)
    }

    func callAsFunction(_ ids: MLXArray) -> MLXArray {
      token(ids) + position.weight
    }
  }
}
