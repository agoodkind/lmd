//
//  LlamaPartitionAffineTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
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

final class LlamaPartitionAffineTests: XCTestCase {
  private typealias Weights = [String: MLXArray]

  private struct Fixture {
    let configuration: Data
    let model: LlamaModel
    let weights: Weights

    init(tied: Bool) throws {
      let json = """
        {
          "model_type":"llama","hidden_size":32,"num_hidden_layers":2,
          "num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":64,
          "vocab_size":32,"max_position_embeddings":32,"rms_norm_eps":0.00001,
          "rope_theta":10000,"tie_word_embeddings":\(tied),"hidden_act":"silu",
          "quantization":{
            "group_size":32,"bits":4,"mode":"affine",
            "model.layers.0.mlp.down_proj":{"group_size":32,"bits":8},
            "model.layers.1.self_attn.q_proj":false
          }
        }
        """
      configuration = Data(json.utf8)
      let config = try JSONDecoder().decode(LlamaConfiguration.self, from: configuration)
      let reference = withRandomState(.init(seed: 42)) { LlamaModel(config) }
      MLXNN.quantize(model: reference) { path, _ in
        if path == "model.layers.1.self_attn.q_proj" { return nil }
        let bits = path == "model.layers.0.mlp.down_proj" ? 8 : 4
        return (32, bits, .affine)
      }
      model = reference
      weights = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
    }

    func session(_ layers: Range<Int>, budget: Int64 = .max, using values: Weights? = nil)
      throws -> LlamaPartition.Session
    {
      try LlamaPartition.Session(
        partition: LlamaPartition(layers: layers, layerCount: 2, availableBytes: budget),
        configuration: configuration,
        weights: values ?? weights
      )
    }
  }

  func testAffineWorkersAndRestoredCacheMatchQuantizedLlama() throws {
    try Device.withDefaultDevice(.cpu) {
      for tied in [true, false] {
        let fixture = try Fixture(tied: tied)
        expect(fixture.weights["model.embed_tokens.weight"]?.dtype) == .uint32
        if !tied { expect(fixture.weights["lm_head.weight"]?.dtype) == .uint32 }
        let first = try fixture.session(0..<1)
        let last = try fixture.session(1..<2)
        let local = try fixture.session(0..<2)
        let checkpoint = Data(repeating: 3, count: 32)
        let prompt: [Int32] = [1, 7, 3]
        let layout = try local.prepareTransfer(
          checkpoint: checkpoint, promptLength: prompt.count, decodeSteps: 2)
        expect(layout.precision) == .float32
        for worker in [first, last] {
          let source = try worker.prepareTransfer(
            checkpoint: checkpoint, promptLength: prompt.count, decodeSteps: nil)
          expect(source) == layout
        }
        let cache = [KVCacheSimple(), KVCacheSimple()]
        var position = 0
        for tokens in [prompt, [5], [8]] {
          // Step the CPU reference one token at a time to preserve the causal prefix.
          var reference: [Float] = []
          for token in tokens {
            let input = MLXArray([token], [1, 1])
            reference = fixture.model(input, cache: cache)[0, -1].asArray(Float.self)
          }
          let state = try first.forward(.tokens(tokens), position: position)
          let data = try JSONEncoder().encode(state)
          let decoded = try JSONDecoder().decode(LlamaPartition.Payload.self, from: data)
          let actual = try last.forward(decoded, position: position)
          check(actual, reference: reference)
          if position == 0 {
            for (index, worker) in [first, last].enumerated() {
              let pair = try worker.exportCache(layer: index)
              try local.restoreCache(
                .init(layout: layout, layer: index), keys: pair.keys, values: pair.values)
            }
          } else {
            let restored = try local.forward(.tokens(tokens), position: position)
            check(restored, reference: reference)
          }
          position += tokens.count
        }
      }
    }
  }

  private func check(_ result: LlamaPartition.Payload, reference: [Float]) {
    guard case .logits(let logits) = result else {
      fail("Expected next-token logits.")
      return
    }
    expect(logits.count) == reference.count
    for (value, target) in zip(logits, reference) {
      expect(value).to(beCloseTo(target, within: 0.0001))
    }
  }

  func testTiedHeadChargesEveryPhysicalTensorOncePerWorker() throws {
    try Device.withDefaultDevice(.cpu) {
      let fixture = try Fixture(tied: true)
      for layers in [0..<1, 1..<2, 0..<2] {
        let selected = fixture.weights.filter { key, _ in
          if key.hasPrefix("model.embed_tokens.") { return true }
          if key == "model.norm.weight" { return layers.contains(1) }
          return layers.contains { key.hasPrefix("model.layers.\($0).") }
        }
        let budget = selected.values.reduce(Int64(0)) { $0 + Int64($1.nbytes) }
        let session = try fixture.session(layers, budget: budget)
        expect(session.vocabularySize) == 32
        expect(try fixture.session(layers, budget: budget - 1)).to(throwError())
      }
    }
  }

  func testActivationPrecisionSurvivesADifferentReceiverNormType() throws {
    try Device.withDefaultDevice(.cpu) {
      let fixture = try Fixture(tied: true)
      var weights = fixture.weights
      let key = "model.layers.1.input_layernorm.weight"
      weights[key] = try XCTUnwrap(weights[key]).asType(.float16)
      let first = try fixture.session(0..<1, using: weights)
      let last = try fixture.session(1..<2, using: weights)
      let full = try fixture.session(0..<2, using: weights)
      let input = LlamaPartition.Payload.tokens([3, 2, 1])
      let sent = try first.forward(input, position: 0)
      let data = try JSONEncoder().encode(sent)
      let received = try JSONDecoder().decode(LlamaPartition.Payload.self, from: data)
      let actual = try last.forward(received, position: 0)
      guard case .logits(let expected) = try full.forward(input, position: 0) else {
        fail("Expected next-token logits.")
        return
      }
      check(actual, reference: expected)
    }
  }

  func testInvalidTripletsFailBeforeTheFirstForwardPass() throws {
    try Device.withDefaultDevice(.cpu) {
      let fixture = try Fixture(tied: false)
      let projection = "model.layers.0.self_attn.k_proj"
      let invalid: [(String, MLXArray?)] = [
        ("model.embed_tokens.scales", nil),
        ("lm_head.biases", nil),
        ("\(projection).weight", .zeros([16, 3], dtype: .uint32)),
        ("\(projection).scales", .ones([32, 1])),
        ("\(projection).biases", .ones([16, 1], dtype: .float16)),
        ("model.layers.1.self_attn.q_proj.scales", .ones([32, 1])),
        ("model.norm.weight", .zeros([32], dtype: .uint32)),
      ]
      for (name, replacement) in invalid {
        var weights = fixture.weights
        weights[name] = replacement
        expect(try fixture.session(0..<2, using: weights)).to(throwError())
      }
    }
  }
}
