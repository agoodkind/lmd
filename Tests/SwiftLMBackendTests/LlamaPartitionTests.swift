//
//  LlamaPartitionTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Nimble
import SwiftLMBackend
import XCTest

final class LlamaPartitionTests: XCTestCase {
  private let configuration = Data(
    """
    {
      "model_type": "llama", "hidden_size": 16, "num_hidden_layers": 2,
      "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 32,
      "vocab_size": 24, "max_position_embeddings": 32, "rms_norm_eps": 0.00001,
      "rope_theta": 10000, "tie_word_embeddings": false, "hidden_act": "silu", "eos_token_id": 3
    }
    """.utf8
  )

  func testSerializedPartitionsMatchTheFullLlamaModel() throws {
    try Device.withDefaultDevice(.cpu) {
      let config = try JSONDecoder().decode(LlamaConfiguration.self, from: configuration)
      let reference = withRandomState(.init(seed: 42)) { LlamaModel(config) }
      let weights = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
      let firstWeights = weights.filter { key, _ in
        key.hasPrefix("model.layers.0.") || key == "model.embed_tokens.weight"
      }
      let lastWeights = weights.filter { key, _ in firstWeights[key] == nil }
      let first = try LlamaPartition.Session(
        partition: LlamaPartition(layers: 0..<1, layerCount: 2, availableBytes: .max),
        configuration: configuration,
        weights: firstWeights,
        generationConfiguration: Data(#"{"eos_token_id":[2,4]}"#.utf8)
      )
      let last = try LlamaPartition.Session(
        partition: LlamaPartition(layers: 1..<2, layerCount: 2, availableBytes: .max),
        configuration: configuration,
        weights: lastWeights
      )
      expect(first.stopTokens) == Set<Int32>([2, 4])
      expect(last.stopTokens) == Set<Int32>([3])
      // MLXLMCommon's CPU attention reads only explicit masks. Decoding one token
      // at a time limits the reference model to the current prefix.
      let cache = [KVCacheSimple(), KVCacheSimple()]
      let steps: [[Int32]] = [[1, 7, 3], [5], [8]]
      var position = 0
      for tokens in steps {
        var expected: [Float] = []
        for token in tokens {
          let prompt = MLXArray([token]).reshaped(1, 1)
          expected = reference(prompt, cache: cache)[0, -1].asArray(Float.self)
        }
        let state = try first.forward(.tokens(tokens), position: position)
        let data = try JSONEncoder().encode(state)
        let input = try JSONDecoder().decode(LlamaPartition.Payload.self, from: data)
        let result = try last.forward(input, position: position)
        guard case .logits(let actual) = result else {
          fail("The final partition must return logits.")
          return
        }
        expect(actual.count) == expected.count
        for (value, target) in zip(actual, expected) {
          expect(value).to(beCloseTo(target, within: 0.00001))
        }
        position += tokens.count
      }
      expect(try first.forward(.tokens([1]), position: 0)).to(throwError())
    }
  }

  func testRejectsActualWeightsThatExceedThePeerBudget() throws {
    try Device.withDefaultDevice(.cpu) {
      let partition = LlamaPartition(layers: 0..<1, layerCount: 2, availableBytes: 1)
      let weights = ["model.embed_tokens.weight": MLXArray.ones([24, 16])]
      expect(
        try partition.forward(.tokens([1]), configuration: self.configuration, weights: weights)
      )
      .to(
        throwError { error in
          expect(error.localizedDescription).to(contain("weight budget"))
        })
    }
  }
}
