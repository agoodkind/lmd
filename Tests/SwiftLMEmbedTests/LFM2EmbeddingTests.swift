//
//  LFM2EmbeddingTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXEmbedders
import Nimble
import SwiftLMCore
import SwiftLMTrace
import XCTest

@testable import SwiftLMEmbed

final class LFM2EmbeddingTests: XCTestCase {
  private let metadata = """
    {"model_type":"lfm2","architectures":["Lfm2BidirectionalModel"],
     "mlx":{"head":"embedding","pooling":"cls"},"bos_token_id":1,"vocab_size":32,
     "hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"num_hidden_layers":2,
     "layer_types":["conv","full_attention"],"intermediate_size":32,"block_multiple_of":8,
     "max_position_embeddings":128000}
    """

  private func policy(_ config: LFM2BidirectionalConfiguration) throws -> LFM2Input {
    let data = Data(
      #"{"max_length":512,"add_bos_token":true,"add_eos_token":false}"#.utf8)
    return try LFM2Input(metadata: Data(metadata.utf8), tokenizer: data, config: config)
  }

  func testOnlyTheBidirectionalCLSHeadSelectsMLX() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: folder) }
    let target = ModelDescriptor(
      id: "lfm", displayName: "encoder", path: folder.path, sizeBytes: 1, kind: .embedding)
    let file = folder.appendingPathComponent("config.json")
    try Data(metadata.utf8).write(to: file)
    expect(try EmbeddingBackendSelector.select(descriptor: target)) == .mlx
    for invalid in [
      metadata.replacingOccurrences(of: #""embedding""#, with: #""colbert""#),
      metadata.replacingOccurrences(of: "cls", with: "mean"),
      metadata.replacingOccurrences(of: "Lfm2BidirectionalModel", with: "Lfm2ForCausalLM"),
    ] {
      try Data(invalid.utf8).write(to: file)
      expect(try EmbeddingBackendSelector.select(descriptor: target)).to(throwError())
    }
  }

  func testLengthIncludesStartTokenAndRejectsTruncation() throws {
    let config = try JSONDecoder().decode(
      LFM2BidirectionalConfiguration.self, from: Data(metadata.utf8))
    let input = try policy(config)
    let query = "query: cat"
    let document = "document: cat"
    let ids = try input.encode([query, document]) { text in
      switch text {
      case query: [5, 6]
      case document: [7, 6]
      default: []
      }
    }
    expect(ids) == [[1, 5, 6], [1, 7, 6]]
    let boundary = String(repeating: "a", count: 511)
    func encode(_ text: String) -> [Int] { Array(repeating: 3, count: text.count) }
    expect(try input.encode([boundary], tokenize: encode).first?.count) == 512
    expect(try input.encode([query, boundary + "a"], tokenize: encode)).to(throwError())
  }

  func testMixedLengthsMatchIndependentCLSRowsInInputOrder() throws {
    let config = try JSONDecoder().decode(
      LFM2BidirectionalConfiguration.self, from: Data(metadata.utf8))
    try Device.withDefaultDevice(.cpu) {
      let model = withRandomState(.init(seed: 42)) { LFM2BidirectionalModel(config) }
      let ids = [[1, 4], [1, 7, 9, 6, 2], [1, 8]]
      let result = try MLXEmbeddingBackend.embeddings(
        ids,
        model: model,
        pooling: Pooling(strategy: .cls),
        padding: 7,
        trace: TraceContext(modelID: "lfm", modelKind: .embedding))
      expect(result.realTokens) == 9
      guard case .vectors(let rows) = result.output else {
        fail("Expected pooled LFM2 vectors.")
        return
      }
      expect(rows.count) == ids.count
      for (tokens, row) in zip(ids, rows) {
        let output = model(MLXArray(tokens).reshaped(1, tokens.count))
        let hidden = try XCTUnwrap(output.hiddenStates)
        let expected = hidden[0, 0].asType(.float32).l2Normalized()
        expect(allClose(MLXArray(row), expected, atol: 1e-5).item(Bool.self)) == true
      }
    }
  }
}
