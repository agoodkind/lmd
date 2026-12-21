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
import MLXNN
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

  func testNativeActivationTransfersMatchSingleWorkerPromptAndDecode() throws {
    try Device.withDefaultDevice(.cpu) {
      let config = try JSONDecoder().decode(LlamaConfiguration.self, from: configuration)
      let model = withRandomState(.init(seed: 34)) { LlamaModel(config) }
      let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
      func session(_ range: Range<Int>) throws -> LlamaPartition.Session {
        try LlamaPartition.Session(
          partition: .init(layers: range, layerCount: 2, availableBytes: .max),
          configuration: configuration,
          weights: weights)
      }
      let reference = try session(0..<2)
      let first = try session(0..<1)
      let last = try session(1..<2)
      var position = 0
      let steps: [[Int32]] = [[1, 5, 8], [4], [3]]
      for tokens in steps {
        var activation: MLXArray?
        let intermediate = try first.forward(
          tokens: tokens,
          length: tokens.count,
          position: position,
          receive: { _ in throw UnexpectedTransfer() },
          send: { activation = $0 })
        expect(intermediate) == nil
        let result = try last.forward(
          tokens: nil,
          length: tokens.count,
          position: position,
          receive: { shape in
            let received = try XCTUnwrap(activation)
            expect(shape) == [1, tokens.count, 16]
            expect(received.shape) == shape
            return received
          },
          send: { _ in throw UnexpectedTransfer() })
        let resultFromReference = try reference.forward(.tokens(tokens), position: position)
        guard case .logits(let expected) = resultFromReference else {
          fail("The full worker must return logits.")
          return
        }
        expect(result) == expected
        position += tokens.count
      }
    }
  }

  private struct UnexpectedTransfer: Error {}

  private func qwenConfiguration(affine: Bool) -> Data {
    let quantization = affine ? #","quantization":{"group_size":32,"bits":4}"# : ""
    return Data(
      """
      {
        "model_type":"qwen2","hidden_size":32,"num_hidden_layers":2,
        "num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":64,
        "vocab_size":32,"max_position_embeddings":32,"rms_norm_eps":0.00001,
        "rope_theta":10000,"tie_word_embeddings":false\(quantization)
      }
      """.utf8)
  }

  func testQwen2PartitionsMatchTheBiasedReferenceBeforeAndAfterQuantization() throws {
    try Device.withDefaultDevice(.cpu) {
      for affine in [false, true] {
        let data = qwenConfiguration(affine: affine)
        let config = try JSONDecoder().decode(Qwen2Configuration.self, from: data)
        let reference = withRandomState(.init(seed: 42)) { Qwen2Model(config) }
        if affine { MLXNN.quantize(model: reference, groupSize: 32, bits: 4, mode: .affine) }
        let weights = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
        for name in ["q_proj", "k_proj", "v_proj"] {
          let key = "model.layers.0.self_attn.\(name)"
          let bias = try XCTUnwrap(weights[key + ".bias"])
          expect(abs(bias).max().item(Float.self)) > 0
          expect(weights[key + ".biases"] != nil) == affine
        }
        let workers = try (0..<2).map { index in
          try LlamaPartition.Session(
            partition: .init(layers: index..<(index + 1), layerCount: 2, availableBytes: .max),
            configuration: data,
            weights: weights)
        }
        let cache = [KVCacheSimple(), KVCacheSimple()]
        var position = 0
        let steps: [[Int32]] = [[1, 7, 3], [5], [8]]
        for tokens in steps {
          var expected: [Float] = []
          for token in tokens {
            let input = MLXArray([token], [1, 1])
            expected = reference(input, cache: cache)[0, -1].asArray(Float.self)
          }
          let state = try workers[0].forward(.tokens(tokens), position: position)
          let result = try workers[1].forward(state, position: position)
          guard case .logits(let actual) = result else {
            fail("Expected Qwen2 logits.")
            return
          }
          expect(actual.count) == expected.count
          for (value, target) in zip(actual, expected) {
            expect(value).to(beCloseTo(target, within: 0.0001))
          }
          position += tokens.count
        }
      }
    }
  }

  func testQwen2SessionRequiresValidBiasesWithinTheWeightBudget() throws {
    try Device.withDefaultDevice(.cpu) {
      let data = qwenConfiguration(affine: false)
      let config = try JSONDecoder().decode(Qwen2Configuration.self, from: data)
      let reference = withRandomState(.init(seed: 42)) { Qwen2Model(config) }
      let weights = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
      let budget = weights.values.reduce(Int64(0)) { $0 + Int64($1.nbytes) }
      func session(_ values: [String: MLXArray], limit: Int64) throws -> LlamaPartition.Session {
        try LlamaPartition.Session(
          partition: .init(layers: 0..<2, layerCount: 2, availableBytes: limit),
          configuration: data,
          weights: values)
      }
      expect(try session(weights, limit: budget).vocabularySize) == 32
      expect(try session(weights, limit: budget - 1)).to(throwError())
      let prefix = "model.layers.1.self_attn."
      let invalid: [(String, MLXArray?)] = [
        ("q_proj.bias", nil), ("k_proj.bias", .zeros([32])),
        ("v_proj.bias", .zeros([16], dtype: .uint32)), ("o_proj.bias", .zeros([32])),
      ]
      for (key, replacement) in invalid {
        var edited = weights
        edited[prefix + key] = replacement
        expect(try session(edited, limit: .max)).to(throwError())
      }
    }
  }

  func testLlamaStillRequiresExplicitSiLUAndBiasFreeAttention() throws {
    try Device.withDefaultDevice(.cpu) {
      let config = try JSONDecoder().decode(LlamaConfiguration.self, from: configuration)
      let reference = withRandomState(.init(seed: 42)) { LlamaModel(config) }
      var weights = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
      let partition = LlamaPartition(layers: 0..<2, layerCount: 2, availableBytes: .max)
      let json = try XCTUnwrap(String(data: configuration, encoding: .utf8))
      for field in [#""hidden_act": null"#, #""hidden_act": "silu", "attention_bias": true"#] {
        let changed = json.replacingOccurrences(of: #""hidden_act": "silu""#, with: field)
        expect(
          try LlamaPartition.Session(
            partition: partition, configuration: Data(changed.utf8), weights: weights)
        ).to(throwError())
      }
      weights["model.layers.0.self_attn.q_proj.bias"] = .zeros([16])
      expect(
        try LlamaPartition.Session(
          partition: partition, configuration: self.configuration, weights: weights)
      ).to(throwError())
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

// MARK: - LlamaPartitionTests

extension LlamaPartitionTests {
  private func qwen3Configuration(affine: Bool = false) -> Data {
    let packing = affine ? #","quantization":{"group_size":32,"bits":4}"# : ""
    return Data(
      """
      {
        "model_type":"qwen3","hidden_size":32,"num_hidden_layers":2,
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
        "intermediate_size":64,"vocab_size":32,"rms_norm_eps":0.000001,
        "eos_token_id":[2,5],"tie_word_embeddings":\(affine),"rope_theta":50000,
        "use_sliding_window":false,"layer_types":["full_attention","full_attention"]\(packing)
      }
      """.utf8)
  }

  private func checkQwen3(
    _ result: LlamaPartition.Payload, tokens: [Int32], reference: Qwen3Model
  ) throws {
    guard case .logits(let logits) = result else {
      fail("The last Qwen3 partition must return logits.")
      return
    }
    let cache = try reference.newCache(parameters: nil)
    var expected: [Float] = []
    for token in tokens {
      expected = reference(MLXArray([token], [1, 1]), cache: cache)[0, -1].asArray(Float.self)
    }
    expect(logits.count) == expected.count
    for (value, target) in zip(logits, expected) {
      expect(value).to(beCloseTo(target, within: 0.0001))
    }
  }

  func testQwen3RanksMatchReferenceAcrossPromptEditsAndReplay() throws {
    try Device.withDefaultDevice(.cpu) {
      for affine in [false, true] {
        let data = qwen3Configuration(affine: affine)
        let config = try JSONDecoder().decode(Qwen3Configuration.self, from: data)
        let reference = withRandomState(.init(seed: 53)) { Qwen3Model(config) }
        let scales = MLXArray((1...16).map { Float($0) / 16 })
        let norms = [
          "model.layers.0.self_attn.q_norm.weight": scales,
          "model.layers.0.self_attn.k_norm.weight": 1 + scales,
        ]
        reference.update(parameters: ModuleParameters.unflattened(norms))
        if affine { MLXNN.quantize(model: reference, groupSize: 32, bits: 4, mode: .affine) }
        let weights = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
        let sessions = try (0..<2).map { index in
          let rank = try LlamaPartition.Rank(
            partition: .init(layers: index..<(index + 1), layerCount: 2, availableBytes: .max),
            configuration: data,
            weights: weights)
          expect(rank.stopTokens) == Set<Int32>([2, 5])
          expect(rank.contextLength) == 32_768
          return LlamaPartition.Sessions(rank: rank)
        }
        let original: [Int32] = [21, 3, 8, 11, 4]
        let reordered: [Int32] = [21, 3, 4, 8, 11]
        for (prompt, offset) in [(original, 0), (reordered, 2), (reordered, 4)] {
          let suffix = Array(prompt.dropFirst(offset))
          var input = LlamaPartition.Payload.tokens(suffix)
          for worker in sessions {
            expect(try worker.begin(id: 0, tokens: prompt)) == offset
            input = try worker.step(id: 0, prefill: true).forward(input, position: offset)
          }
          try checkQwen3(input, tokens: prompt, reference: reference)
          input = .tokens([19])
          for worker in sessions {
            let operation = try worker.step(id: 0, prefill: false)
            input = try operation.forward(input, position: prompt.count)
            try worker.finish(id: 0)
          }
          try checkQwen3(input, tokens: prompt + [19], reference: reference)
        }
      }
    }
  }

  func testQwen3RequiresBothHeadNormsAndBiasFreeProjectionWeights() throws {
    try Device.withDefaultDevice(.cpu) {
      let data = qwen3Configuration()
      let config = try JSONDecoder().decode(Qwen3Configuration.self, from: data)
      let model = withRandomState(.init(seed: 37)) { Qwen3Model(config) }
      let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
      let bytes = weights.values.reduce(Int64(0)) { $0 + Int64($1.nbytes) }
      func rank(_ values: [String: MLXArray], budget: Int64) throws -> LlamaPartition.Rank {
        try LlamaPartition.Rank(
          partition: .init(layers: 0..<2, layerCount: 2, availableBytes: budget),
          configuration: data,
          weights: values,
          generationConfiguration: Data(#"{"eos_token_id":9}"#.utf8))
      }
      let loaded = try rank(weights, budget: bytes)
      expect(loaded.stopTokens) == Set<Int32>([9])
      let transfer = try loaded.makeSession().prepareTransfer(
        checkpoint: Data(repeating: 4, count: 32), promptLength: 3, decodeSteps: nil)
      expect(transfer.shape) == [1, 2, 3, 16]
      expect(try rank(weights, budget: bytes - 1)).to(throwError())
      let invalid: [(String, MLXArray?)] = [
        ("q_norm.weight", nil), ("k_norm.weight", .ones([8])), ("q_proj.bias", .zeros([64])),
      ]
      for (key, matrix) in invalid {
        var edited = weights
        edited["model.layers.1.self_attn." + key] = matrix
        expect(try rank(edited, budget: .max)).to(throwError())
      }
    }
  }
}
