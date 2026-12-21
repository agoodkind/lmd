//
//  ScoringBackendTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDServing
import MLXLMCommon
import Nimble
import XCTest

final class ScoringBackendTests: XCTestCase {
  func testRerankReturnsTheBestDocumentWithItsOriginalIndex() async throws {
    let model = "fixture"
    let limit = 64
    let step = 16
    let bestScore = 0.75
    let scores: RerankerContainer.ScoreOperation = { query, documents, _, options in
      guard options.maxBatchTokens == limit, options.prefillStepSize == step else {
        throw ScoringError("options", "Expected the configured batch and prefill limits.")
      }
      return documents.map { $0 == query ? bestScore : 0 }
    }
    let encoder = RerankerContainer(
      modelID: model, scoreKind: .normalizedRelevance, scoreOperation: scores)
    let request = Data(
      #"{"query":"pear","documents":["apple","pear"],"top_n":1,"return_documents":true}"#.utf8)
    let options = ScoringOptions(modelID: model, limit: limit, prefillSize: step)
    let result = try await ScoringBackend.encoder(encoder).score(
      request, operation: .rerank, options: options)
    let response = try JSONDecoder().decode(JSONValue.self, from: result)
    let expected: JSONValue = .object([
      "model": .string(model),
      "results": .array([
        .object([
          "index": .int(1),
          "document": .object(["text": .string("pear")]),
          "relevance_score": .double(bestScore),
        ])
      ]),
    ])
    expect(response) == expected
  }
}
