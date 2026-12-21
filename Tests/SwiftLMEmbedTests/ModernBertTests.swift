//
//  ModernBertTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLX
import MLXEmbedders
import Nimble
import XCTest

final class ModernBertTests: XCTestCase {
  func testRegisteredRerankerUsesExplicitPositionsWithAnOddLocalWindow() async throws {
    let metadata = """
      {"model_type":"modernbert","architectures":["ModernBertForSequenceClassification"],
       "vocab_size":16,"hidden_size":8,"num_attention_heads":2,"num_hidden_layers":2,
       "intermediate_size":12,"max_position_embeddings":16,"hidden_activation":"relu",
       "local_attention":3,"num_labels":1}
      """
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let model = try await withRandomState(MLXRandom.RandomState(seed: 97)) {
        try await EmbedderTypeRegistry.shared.createModel(
          configuration: Data(metadata.utf8), modelType: "modernbert")
      }
      let reranker = try XCTUnwrap(model as? any RerankerModel)
      let tokens = MLXArray([1, 2, 3], [1, 3])
      func score(_ positions: [Int]) throws -> Float {
        let logits = try reranker.score(
          tokens,
          positionIds: MLXArray(positions, [1, 3]),
          tokenTypeIds: nil,
          attentionMask: nil)
        expect(logits.shape) == [1, 1]
        return logits.item(Float.self)
      }
      let ordinary = try score([0, 1, 2])
      let spaced = try score([0, 4, 8])
      expect(ordinary.isFinite) == true
      expect(spaced.isFinite) == true
      expect(spaced) != ordinary
    }
  }
}
