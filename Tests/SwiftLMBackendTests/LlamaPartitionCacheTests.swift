//
//  LlamaPartitionCacheTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import Nimble
import XCTest

@testable import SwiftLMBackend

final class LlamaPartitionCacheTests: XCTestCase {
  private let config = Data(
    """
    {
      "model_type": "llama", "hidden_size": 16, "num_hidden_layers": 2,
      "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 32,
      "vocab_size": 24, "max_position_embeddings": 32, "rms_norm_eps": 0.00001,
      "rope_theta": 10000, "tie_word_embeddings": false, "hidden_act": "silu"
    }
    """.utf8
  )
  private let checkpoint = Data(repeating: 7, count: 32)

  private func tinyWeights() throws -> [String: MLXArray] {
    let configuration = try JSONDecoder().decode(LlamaConfiguration.self, from: config)
    let model = withRandomState(.init(seed: 42)) { LlamaModel(configuration) }
    return Dictionary(uniqueKeysWithValues: model.parameters().flattened())
  }

  private func session(
    _ range: Range<Int>, weights: [String: MLXArray], budget: Int64 = .max
  ) throws -> LlamaPartition.Session {
    try LlamaPartition.Session(
      partition: LlamaPartition(layers: range, layerCount: 2, availableBytes: budget),
      configuration: config,
      weights: weights
    )
  }

  func testDecodeAfterTwoWorkerPrefillMatchesFullPrefixLogits() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let first = try session(0..<1, weights: weights)
      let second = try session(1..<2, weights: weights)
      let local = try session(0..<2, weights: weights)
      var prefix: [Int32] = [1, 7, 3]
      let workers = [first, second]
      let localLayout = try local.prepareTransfer(
        checkpoint: checkpoint, promptLength: prefix.count, decodeSteps: 2)
      var input = LlamaPartition.Payload.tokens(prefix)
      for (layer, worker) in workers.enumerated() {
        let layout = try worker.prepareTransfer(
          checkpoint: checkpoint, promptLength: prefix.count, decodeSteps: nil)
        input = try worker.forward(input, position: 0)
        let tensors = try worker.exportCache(layer: layer)
        let header = LlamaPartitionCache.Header(layout: layout, layer: layer)
        let data = try JSONEncoder().encode(header)
        let decoded = try JSONDecoder().decode(LlamaPartitionCache.Header.self, from: data)
        try localLayout.validate(decoded, layer: layer)
        try local.restoreCache(decoded, keys: tensors.keys, values: tensors.values)
      }
      for token: Int32 in [5, 8] {
        let result = try local.forward(.tokens([token]), position: prefix.count)
        prefix.append(token)
        let full = try session(0..<2, weights: weights)
        let expected = try full.forward(.tokens(prefix), position: 0)
        guard case .logits(let actual) = result, case .logits(let reference) = expected else {
          fail("The decoder must return logits.")
          return
        }
        expect(actual.count) == reference.count
        for (value, target) in zip(actual, reference) {
          expect(value).to(beCloseTo(target, within: 0.00001))
        }
      }
    }
  }

  func testRejectsMismatchedTruncatedDuplicateAndIncompleteCaches() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let local = try session(0..<2, weights: weights)
      let layout = try local.prepareTransfer(
        checkpoint: checkpoint, promptLength: 3, decodeSteps: 1)
      let first = LlamaPartitionCache.Header(layout: layout, layer: 0)
      let data = Data(repeating: 0, count: layout.tensorBytes)
      let different = try LlamaPartitionCache(
        checkpoint: Data(repeating: 8, count: 32),
        offset: 3,
        layers: 2,
        heads: 1,
        width: 8,
        dtype: .float32
      )
      let wrongShape = try LlamaPartitionCache(
        checkpoint: checkpoint, offset: 3, layers: 2, heads: 2, width: 4, dtype: .float32)
      let wrongOffset = try LlamaPartitionCache(
        checkpoint: checkpoint, offset: 2, layers: 2, heads: 1, width: 8, dtype: .float32)
      for mismatch in [different, wrongShape, wrongOffset] {
        let header = LlamaPartitionCache.Header(layout: mismatch, layer: 0)
        expect(try local.restoreCache(header, keys: data, values: data)).to(throwError())
      }
      expect(try local.restoreCache(first, keys: data, values: data.dropLast())).to(throwError())
      try local.restoreCache(first, keys: data, values: data)
      expect(try local.restoreCache(first, keys: data, values: data)).to(throwError())
      expect(try local.forward(.tokens([5]), position: 3)).to(throwError())
    }
  }

  func testLocalBudgetIncludesDecodeCacheBeyondThePrompt() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let weightBytes = weights.values.reduce(Int64(0)) { $0 + Int64($1.nbytes) }
      let local = try session(0..<2, weights: weights, budget: weightBytes)
      expect(
        try local.prepareTransfer(checkpoint: self.checkpoint, promptLength: 3, decodeSteps: 2)
      )
      .to(throwError())
    }
  }
}
