//
//  Qwen2CodeEmbeddingTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXEmbedders
import Nimble
import SwiftLMTrace
import XCTest

@testable import SwiftLMEmbed

final class Qwen2CodeEmbeddingTests: XCTestCase {
  func testQwen2CodeEmbeddingPoolsLastRealTokenAndPreservesDirection() async throws {
    let metadata = """
      {"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"vocab_size":32,
       "hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
       "rms_norm_eps":0.000001,"intermediate_size":32,"max_position_embeddings":64}
      """
    try await Device.withDefaultDevice(.cpu) {
      let model = try await EmbedderTypeRegistry.shared.createModel(
        configuration: Data(metadata.utf8), modelType: "qwen2")
      let ids = [[1, 4], [1, 7, 9, 6]]
      let result = try MLXEmbeddingBackend.embeddings(
        ids,
        model: model,
        pooling: Pooling(strategy: .first),
        padding: 4,
        trace: TraceContext(modelID: "qwen2", modelKind: .embedding))
      expect(result.realTokens) == 6
      for (tokens, row) in zip(ids, result.rows) {
        let output = model(
          MLXArray(tokens).reshaped(1, tokens.count),
          positionIds: nil,
          tokenTypeIds: nil,
          attentionMask: nil)
        let hidden = try XCTUnwrap(output.hiddenStates)
        let expected = hidden[0, tokens.count - 1].asType(.float32).l2Normalized()
        expect(allClose(MLXArray(row), expected, atol: 1e-5).item(Bool.self)) == true
      }
    }
  }
}
