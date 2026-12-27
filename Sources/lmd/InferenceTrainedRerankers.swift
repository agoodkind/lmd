//
//  InferenceTrainedRerankers.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-26.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceTrainedRerankers")

enum InferenceTrainedRerankers {
  static let repos = [
    "Alibaba-NLP/gte-reranker-modernbert-base",
    "BAAI/bge-reranker-base",
  ]

  private struct Ranking: Decodable {
    struct Result: Decodable, Equatable {
      let index: Int
      let relevanceScore: Double
      let document: Document
    }

    struct Document: Decodable, Equatable {
      let text: String
    }

    let results: [Result]
  }

  static func verify(
    _ checkpoint: InferenceCheckpoint, label: String, context: InferenceContext
  ) async throws {
    let documents = [
      "A sourdough starter needs a daily feeding of flour and water.",
      "Charged particles from the Sun collide with atmospheric gases to produce the northern lights.",
    ]
    let queries = ["How do I feed a sourdough starter?", "What causes the northern lights?"]
    for (index, query) in queries.enumerated() {
      let request: [String: JSONValue] = [
        "model": .string(checkpoint.repo), "query": .string(query),
        "documents": .array(documents.map(JSONValue.string)), "return_documents": .bool(true),
      ]
      let trial = "\(label)-query-\(index)"
      let full = try await rank(request, label: trial, context: context)
      let order = [index, 1 - index]
      guard full.map(\.index) == order, full.map(\.document.text) == order.map({ documents[$0] }),
        full[0].relevanceScore > full[1].relevanceScore
      else { throw InferenceFailure("Expected \(trial) to rank document \(index) first.") }

      var limited = request
      limited["top_n"] = .int(1)
      let best = try await rank(limited, label: "\(trial)-top", context: context)
      guard best == [full[0]]
      else { throw InferenceFailure("Expected \(trial) to preserve the top result and its score.") }
    }
    log.notice("inference.reranker_verified model=\(checkpoint.repo, privacy: .public)")
  }

  private static func rank(
    _ request: [String: JSONValue], label: String, context: InferenceContext
  ) async throws -> [Ranking.Result] {
    let data = try await context.exchange("/v1/rerank", label: label, body: .object(request))
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    return try decoder.decode(Ranking.self, from: data).results
  }
}
