//
//  ColQwenMedia.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXVLM
import SwiftLMBackend
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMMetrics

private let log = AppLogger.logger(category: "ColQwenMedia")

enum ColQwenMedia {
  static func text(_ inputs: [String], model: ColQwen25Retriever, maximumInputTokens: Int)
    async throws
    -> EmbeddingForwardResult
  {
    try await embed(
      inputs, model: model, maximumInputTokens: maximumInputTokens, prepare: textInput)
  }

  static func forward(
    _ items: [OpenAIEmbeddingRequest.Item], model: ColQwen25Retriever, maximumInputTokens: Int
  ) async throws -> EmbeddingForwardResult {
    try await embed(items, model: model, maximumInputTokens: maximumInputTokens, prepare: itemInput)
  }

  static func itemInput(_ item: OpenAIEmbeddingRequest.Item) throws -> ColQwen25Input {
    guard item.audio == nil else { throw EmbeddingMediaError.unsupported }
    if let image = item.image {
      guard item.text == nil else { throw EmbeddingMediaError.invalidItem }
      return .image(
        try EmbeddingMedia.decodeImage(
          image, maximumSourcePixels: ColQwen25InputPolicy.maximumSourcePixels))
    }
    guard let text = item.text else { throw EmbeddingMediaError.invalidItem }
    return try textInput(text)
  }

  private static func textInput(_ text: String) throws -> ColQwen25Input {
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw EmbeddingMediaError.invalidItem
    }
    return .text(text)
  }

  private static func embed<Input: Sendable>(
    _ inputs: [Input],
    model: ColQwen25Retriever,
    maximumInputTokens: Int,
    prepare: @Sendable (Input) throws -> ColQwen25Input
  ) async throws -> EmbeddingForwardResult {
    var matrices = [[[Float]]]()
    var remainingBytes = MatrixBlob.maximumPayloadBytes
    var tokens = 0
    for (index, input) in inputs.enumerated() {
      try Task.checkCancellation()
      let rows = try await evaluate(
        prepare(input),
        model: model,
        remainingBytes: remainingBytes,
        maximumInputTokens: maximumInputTokens,
        index: index)
      guard rows.count == 1, let item = rows.first else { throw MatrixBlobError.invalidShape }
      let bytes = try MatrixBlob.payloadBytes(item.vectors)
      guard bytes <= remainingBytes else { throw MatrixBlobError.payloadTooLarge }
      remainingBytes -= bytes
      matrices.append(item.vectors)
      tokens += item.tokenCount
    }
    SwiftLMMetrics.observeValue("lmd_embed_batch_tokens_real", Double(tokens))
    log.debug("embedding.matrices_computed count=\(matrices.count, privacy: .public)")
    return EmbeddingForwardResult(output: .matrices(matrices), realTokens: tokens)
  }

  private static func evaluate(
    _ input: sending ColQwen25Input,
    model: ColQwen25Retriever,
    remainingBytes: Int,
    maximumInputTokens: Int,
    index: Int
  ) async throws -> [ColQwen25Embedding] {
    do {
      return try await model.embed(
        [input], maximumOutputBytes: remainingBytes, maximumInputTokens: maximumInputTokens)
    } catch let ColQwen25Error.contextExceeded(count, limit) {
      throw EmbeddingInputTooLong(index: index, tokenCount: count, limit: limit)
    } catch ColQwen25Error.outputTooLarge {
      throw MatrixBlobError.payloadTooLarge
    } catch ColQwen25Error.input {
      throw EmbeddingMediaError.invalidItem
    } catch VLMError.imageProcessingFailure {
      throw EmbeddingMediaError.image
    }
  }
}
