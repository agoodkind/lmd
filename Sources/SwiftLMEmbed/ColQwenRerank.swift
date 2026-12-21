//
//  ColQwenRerank.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Accelerate
import AppLogger
import Foundation
import MLXVLM
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "ColQwenRerank")

enum ColQwenRerank {
  private static let maximumScalarProducts: Int64 = 268_435_456

  static func response(
    _ request: OpenAIRerankRequest, model: ColQwen25Retriever, maximumInputTokens: Int
  ) async throws -> OpenAIRerankRequest.Response {
    try request.validate()
    let query = try await rows(
      .query(request.query),
      model: model,
      bytes: MatrixBlob.maximumPayloadBytes,
      maximumInputTokens: maximumInputTokens,
      invalidInput: .query)
    let remainingBytes = MatrixBlob.maximumPayloadBytes - (try MatrixBlob.payloadBytes(query))
    var operations = maximumScalarProducts
    var results: [OpenAIRerankRequest.Result] = []
    for (index, input) in request.documents.enumerated() {
      try Task.checkCancellation()
      let document = try await rows(
        ColQwenMedia.itemInput(input.embeddingItem()),
        model: model,
        bytes: remainingBytes,
        maximumInputTokens: maximumInputTokens,
        invalidInput: .documents)
      let score = try score(query: query, document: document, remainingOperations: &operations)
      results.append(
        .init(
          index: index, relevanceScore: score, document: request.returnDocuments ? input : nil))
    }
    results.sort { first, second in
      if first.relevanceScore == second.relevanceScore { return first.index < second.index }
      return first.relevanceScore > second.relevanceScore
    }
    let resultCount = min(request.topN ?? results.count, results.count)
    log.debug("rerank.colqwen25_completed documents=\(results.count, privacy: .public)")
    return .init(model: request.model, results: Array(results.prefix(resultCount)))
  }

  private static func rows(
    _ input: sending ColQwen25Input,
    model: ColQwen25Retriever,
    bytes: Int,
    maximumInputTokens: Int,
    invalidInput: OpenAIRerankRequest.Failure
  ) async throws -> [[Float]] {
    do {
      let results = try await model.embed(
        [input], maximumOutputBytes: bytes, maximumInputTokens: maximumInputTokens)
      guard let embedding = results.first else { throw MatrixBlobError.invalidShape }
      return embedding.vectors
    } catch ColQwen25Error.outputTooLarge {
      throw OpenAIRerankRequest.Failure.workLimit
    } catch ColQwen25Error.contextExceeded {
      throw OpenAIRerankRequest.Failure.workLimit
    } catch ColQwen25Error.input {
      throw invalidInput
    } catch VLMError.imageProcessingFailure {
      throw EmbeddingMediaError.image
    }
  }

  static func score(
    query: [[Float]], document: [[Float]], remainingOperations: inout Int64
  ) throws -> Double {
    guard let first = query.first, !first.isEmpty, !document.isEmpty,
      query.allSatisfy({ $0.count == first.count }),
      document.allSatisfy({ $0.count == first.count })
    else { throw MatrixBlobError.invalidShape }
    let width = Int64(first.count)
    let rows = Int64(query.count)
    let documents = Int64(document.count)
    guard rows <= remainingOperations / width / documents else {
      throw OpenAIRerankRequest.Failure.workLimit
    }
    remainingOperations -= rows * width * documents
    var score: Double = 0
    for row in query {
      try Task.checkCancellation()
      var best = -Float.infinity
      for candidate in document {
        best = max(best, vDSP.dot(row, candidate))
      }
      score += Double(best)
    }
    guard score.isFinite else { throw MatrixBlobError.invalidShape }
    return score
  }
}
