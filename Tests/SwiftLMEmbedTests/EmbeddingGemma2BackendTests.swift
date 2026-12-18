//
//  EmbeddingGemma2BackendTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXEmbedders
import MLXLMCommon
import Nimble
import SwiftLMCore
import SwiftLMTrace
import XCTest

@testable import SwiftLMEmbed

final class EmbeddingGemma2BackendTests: XCTestCase {
  private let metadata = """
    {"model_type":"embedding_gemma2","architectures":["EmbeddingGemma2Model"],
     "text_config":{"model_type":"embedding_gemma2_text","hidden_size":16,
     "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
     "head_dim":8,"intermediate_size":32,"hidden_size_per_layer_input":8,
     "embedding_dim":12,"vocab_size":32,"rms_norm_eps":1e-6,"sliding_window":2,
     "layer_types":["sliding_attention","full_attention"],
     "per_layer_config":{"01":{"head_dim":8,"num_key_value_heads":1}},
     "rope_parameters":{"full_attention":{"rope_theta":1000000,"rope_type":"default"},
     "sliding_attention":{"rope_theta":10000,"rope_type":"default"}}}}
    """

  func testBackendAcceptsBothEmbeddingGemma2ModelTypes() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: folder) }
    let target = ModelDescriptor(
      id: "gemma", displayName: "encoder", path: folder.path, kind: .embedding)
    let file = folder.appendingPathComponent("config.json")
    for config in [metadata, #"{"model_type":"embedding_gemma2_text"}"#] {
      try Data(config.utf8).write(to: file)
      expect(try EmbeddingBackendSelector.select(descriptor: target)) == .mlx
    }
  }

  func testTaskPrefixesAndBothSpecialTokensCountTowardTheContextLimit() throws {
    let query = "task: search result | query: Swift"
    let document = "title: none | text: Swift"
    let ids = try MLXEmbeddingBackend.gemmaTokens(
      [query, document], begin: 2, end: 1, vocabulary: 32
    ) { text in
      switch text {
      case query: [5, 6]
      case document: [7, 6]
      default: []
      }
    }
    expect(ids) == [[2, 5, 6, 1], [2, 7, 6, 1]]
    func sequence(_ count: Int) throws -> [[Int]] {
      try MLXEmbeddingBackend.gemmaTokens(
        ["payload"], begin: 2, end: 1, vocabulary: 32
      ) { _ in Array(repeating: 3, count: count) }
    }
    expect(try sequence(8_190).first?.count) == 8_192
    expect(try sequence(8_191)).to(throwError())
  }

  func testMaskedBatchPreservesProjectedUnitVectorsAndInputOrder() throws {
    let config = try JSONDecoder().decode(
      EmbeddingGemma2Configuration.self, from: Data(metadata.utf8))
    try Device.withDefaultDevice(.cpu) {
      let model = withRandomState(.init(seed: 42)) { EmbeddingGemma2(config) }
      let ids = [[2, 3, 1, 5, 1], [2, 4, 1], [2, 6, 7, 1]]
      let result = try MLXEmbeddingBackend.embeddings(
        ids,
        model: model,
        pooling: Pooling(strategy: .none),
        padding: 0,
        trace: TraceContext(modelID: "gemma", modelKind: .embedding))
      expect(result.realTokens) == 12
      guard case .vectors(let rows) = result.output else {
        fail("Expected pooled EmbeddingGemma vectors.")
        return
      }
      expect(rows.count) == ids.count
      for (tokens, row) in zip(ids, rows) {
        let expected = model.embed(
          inputIds: MLXArray(tokens).reshaped(1, tokens.count), attentionMask: nil)
        expect(row.count) == 12
        expect(allClose(MLXArray(row), expected[0], atol: 1e-5).item(Bool.self)) == true
        expect(row.reduce(Float.zero) { $0 + $1 * $1 }).to(beCloseTo(1, within: 1e-5))
      }
    }
  }
}
