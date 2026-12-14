//
//  MLXEmbeddingBackendTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXEmbedders
import Nimble
import SwiftLMTrace
import XCTest

@testable import SwiftLMEmbed

final class MLXEmbeddingBackendTests: XCTestCase {
  func testMeanPoolingIgnoresPaddingButIncludesTheMatchingEndToken() throws {
    let data = Data(
      """
      {
        "model_type": "bert", "hidden_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 2, "intermediate_size": 32,
        "vocab_size": 8, "max_position_embeddings": 8
      }
      """.utf8
    )
    try Device.withDefaultDevice(.cpu) {
      let config = try JSONDecoder().decode(BertConfiguration.self, from: data)
      let model = withRandomState(.init(seed: 42)) { BertModel(config) }
      let pooling = Pooling(strategy: .mean)
      let sentence = MLXArray([1, 3, 2]).reshaped(1, 3)
      let output = model(sentence, tokenTypeIds: MLXArray.zeros(like: sentence))
      let expected = pooling(output, normalize: true, applyLayerNorm: true)

      let batch = MLXArray([1, 3, 2, 2, 2, 1, 4, 5, 6, 2]).reshaped(2, 5)
      let actual = MLXEmbeddingBackend.pooledEmbeddings(
        batch,
        lengths: [3, 5],
        model: model,
        pooling: pooling,
        trace: TraceContext(modelID: "tiny-bert", modelKind: .embedding))
      expect(allClose(actual[0], expected[0], atol: 1e-5).item(Bool.self)) == true
    }
  }
}
