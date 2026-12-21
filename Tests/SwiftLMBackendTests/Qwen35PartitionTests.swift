//
//  Qwen35PartitionTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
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

final class Qwen35PartitionTests: XCTestCase {
  private typealias Weights = [String: MLXArray]

  private struct Fixture {
    let data: Data
    let reference: Qwen35TextModel
    let weights: Weights

    init(affine: Bool) throws {
      let packing = affine ? #","quantization":{"group_size":32,"bits":4,"mode":"affine"}"# : ""
      data = Data(
        """
        {
          "model_type":"qwen3_5_text","hidden_size":64,"num_hidden_layers":4,
          "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,
          "intermediate_size":128,"vocab_size":64,"max_position_embeddings":128,
          "rms_norm_eps":0.000001,"rope_theta":100000,"partial_rotary_factor":0.5,
          "hidden_act":"silu","linear_num_key_heads":1,"linear_num_value_heads":2,
          "linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4,
          "full_attention_interval":2,"tie_word_embeddings":\(affine)\(packing)
        }
        """.utf8)
      let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: data)
      let model = withRandomState(.init(seed: 97)) { Qwen35TextModel(config) }
      if affine {
        MLXNN.quantize(model: model) { _, module in
          guard module is Linear || module is Embedding else { return nil }
          return (32, 4, .affine)
        }
      }
      weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
      model.train(false)
      try model.prepare()
      reference = model
    }

    func worker(_ layers: Range<Int>, budget: Int64 = .max, using tensors: Weights? = nil)
      throws -> LlamaPartition.Session
    {
      try LlamaPartition.Session(
        partition: .init(layers: layers, layerCount: 4, availableBytes: budget),
        configuration: data,
        weights: tensors ?? weights)
    }
  }

  func testDenseAndAffineRanksMatchHybridPromptAndDecodeLogits() throws {
    try Device.withDefaultDevice(.cpu) {
      for affine in [false, true] {
        let fixture = try Fixture(affine: affine)
        if affine {
          expect(fixture.weights["model.embed_tokens.weight"]?.dtype) == .uint32
          expect(fixture.weights["model.layers.0.linear_attn.in_proj_qkv.weight"]?.dtype) == .uint32
          expect(fixture.weights["model.layers.3.self_attn.q_proj.weight"]?.dtype) == .uint32
        }
        let first = try fixture.worker(0..<2)
        let last = try fixture.worker(2..<4)
        let cache = try fixture.reference.newCache(parameters: nil)
        let steps: [[Int32]] = [[1, 7, 3, 11, 5], [8], [21]]
        var position = 0
        for tokens in steps {
          let input = MLXArray(tokens, [1, tokens.count])
          let expected = fixture.reference(input, cache: cache)[0, -1].asArray(Float.self)
          let activations = try first.forward(.tokens(tokens), position: position)
          guard case .logits(let logits) = try last.forward(activations, position: position) else {
            fail("The final Qwen3.5 rank must return logits.")
            return
          }
          expect(logits.count) == expected.count
          for (actual, target) in zip(logits, expected) {
            expect(actual).to(beCloseTo(target, within: 0.0001))
          }
          position += tokens.count
        }
      }
    }
  }

  func testRejectsMissingAndMalformedAssignedWeights() throws {
    try Device.withDefaultDevice(.cpu) {
      let fixture = try Fixture(affine: true)
      var scaledNorm = fixture.weights
      scaledNorm["model.layers.3.self_attn.q_norm.scales"] = .ones([1])
      expect(try fixture.worker(2..<4, using: scaledNorm)).to(throwError())
      let invalid: [(String, MLXArray?)] = [
        ("model.layers.2.linear_attn.A_log", nil),
        ("model.layers.2.linear_attn.conv1d.weight", .zeros([128, 3, 1])),
        ("model.layers.2.linear_attn.in_proj_z.scales", nil),
        ("model.layers.3.self_attn.q_norm.weight", .ones([31])),
        ("model.layers.3.self_attn.q_proj.weight", .zeros([64, 8], dtype: .uint32)),
      ]
      for (name, replacement) in invalid {
        var weights = fixture.weights
        _ = try XCTUnwrap(weights[name])
        weights[name] = replacement
        expect(try fixture.worker(2..<4, using: weights)).to(throwError())
      }
    }
  }

  func testReadyWorkerReleasesTheSharedShardBeforeReceivingAPrompt() throws {
    final class Shard: Sendable {}
    try Device.withDefaultDevice(.cpu) {
      let fixture = try Fixture(affine: false)
      let encoded = try MLX.saveToData(arrays: fixture.weights)
      weak var retained: Shard?
      func load() throws -> LlamaPartition.Session {
        let owner = Shard()
        retained = owner
        let bytes = UnsafeMutableRawPointer.allocate(byteCount: encoded.count, alignment: 16)
        encoded.copyBytes(to: bytes.assumingMemoryBound(to: UInt8.self), count: encoded.count)
        let data = Data(
          bytesNoCopy: bytes,
          count: encoded.count,
          deallocator: .custom { [owner] pointer, _ in
            withExtendedLifetime(owner) { pointer.deallocate() }
          })
        let tensors = try MLX.loadArrays(data: data)
        return try fixture.worker(0..<1, using: tensors)
      }
      let session = try autoreleasepool { try load() }
      expect(retained) == nil
      expect(session.position) == 0
      guard case .activations = try session.forward(.tokens([3, 5]), position: 0) else {
        fail("The first worker must return the hidden states.")
        return
      }
    }
  }

  func testFirstRankChargesOnlyItsAssignedTensors() throws {
    try Device.withDefaultDevice(.cpu) {
      let fixture = try Fixture(affine: true)
      let selected = fixture.weights.filter { name, _ in
        name.hasPrefix("model.embed_tokens.") || name.hasPrefix("model.layers.0.")
          || name.hasPrefix("model.layers.1.")
      }
      let budget = selected.values.reduce(Int64(0)) { $0 + Int64($1.nbytes) }
      expect(try fixture.worker(0..<2, budget: budget).vocabularySize) == 64
      expect(try fixture.worker(0..<2, budget: budget - 1)).to(
        throwError { error in
          expect(error.localizedDescription).to(contain("weight budget"))
        })
    }
  }
}

// MARK: - Qwen35PartitionTests

extension Qwen35PartitionTests {
  private func scores(_ payload: LlamaPartition.Payload) throws -> [Float] {
    guard case .logits(let values) = payload else { throw Failure.missingLogits }
    return values
  }

  private enum Failure: Error { case missingLogits }

  func testNestedTextCheckpointRestoresBothCacheTypesAfterWorkerTransfer() throws {
    try Device.withDefaultDevice(.cpu) {
      let fixture = try Fixture(affine: false)
      let text = try XCTUnwrap(String(data: fixture.data, encoding: .utf8))
      let wrapped = Data(#"{"model_type":"qwen3_5","text_config":\#(text)}"#.utf8)
      let tensors = Dictionary(
        uniqueKeysWithValues: fixture.weights.map { ("language_model." + $0.key, $0.value) })
      func session(_ layers: Range<Int>) throws -> LlamaPartition.Session {
        try LlamaPartition.Session(
          partition: .init(layers: layers, layerCount: 4, availableBytes: .max),
          configuration: wrapped,
          weights: tensors)
      }
      let first = try session(0..<1)
      let second = try session(1..<4)
      let local = try session(0..<4)
      let prompt: [Int32] = [5, 12, 9, 4]
      let digest = Data(repeating: 3, count: 32)
      let layout = try local.prepareTransfer(
        checkpoint: digest, promptLength: prompt.count, decodeSteps: 2)
      let recurrent: Int64 = 3 * 128 * 4 + 2 * 32 * 32 * 4
      let attention: Int64 = 2 * 4 * 32 * 4
      expect(try layout.totalBytes) == 2 * (recurrent + attention)
      // Two attention layers grow in 256-row blocks. The recurrent pair sets the scratch peak.
      let reserved = try layout.restoreBytes(positions: 6) { $0 }
      expect(reserved) == 2 * 2 * 256 * 32 * 4 + 4 * recurrent
      expect(try layout.restoreBytes(positions: 3) { $0 }).to(throwError())
      var payload = LlamaPartition.Payload.tokens(prompt)
      for worker in [first, second] {
        let outgoing = try worker.prepareTransfer(
          checkpoint: digest, promptLength: prompt.count, decodeSteps: nil)
        expect(outgoing) == layout
        payload = try worker.forward(payload, position: 0)
      }
      let full = try session(0..<4)
      expect(try self.scores(payload)) == (try scores(full.forward(.tokens(prompt), position: 0)))
      for layer in 0..<4 {
        let worker = layer == 0 ? first : second
        let pair = try worker.exportCache(layer: layer)
        let header = LlamaPartitionCache.Header(layout: layout, layer: layer)
        if layer == 0 {
          expect(try local.restoreCache(header, keys: pair.values, values: pair.keys)).to(
            throwError())
        }
        try local.restoreCache(header, keys: pair.keys, values: pair.values)
      }
      for token: Int32 in [8, 21] {
        let step = LlamaPartition.Payload.tokens([token])
        let actual = try scores(local.forward(step, position: local.position))
        let expected = try scores(full.forward(step, position: full.position))
        expect(actual) == expected
      }
    }
  }

  func testAllRanksResumeOnlyAtCommonRecurrentCheckpoints() throws {
    try Device.withDefaultDevice(.cpu) {
      let fixture = try Fixture(affine: false)
      let ranks = try [0..<1, 1..<2, 2..<4].map { range in
        LlamaPartition.Sessions(rank: try fixture.worker(range).rank)
      }
      let short: [Int32] = [1, 2, 3]
      let extended = short + [4, 5]
      let prompt: [Int32] = [3, 9, 4, 2, 7]
      let second: [Int32] = [1, 8, 3, 7]
      let requests: [([Int32], Int)] = [
        (short, 0), (extended, 3), (short, 2), (extended, 4),
        (prompt, 0), (second, 0), (prompt, 4), (second, 3), (prompt + [8], 5),
        (second + [7], 4), (prompt + [6], 5), ([3, 9, 4, 7, 8], 0),
      ]
      for (id, request) in requests.enumerated() {
        let (tokens, expectedPrefix) = request
        var payload = LlamaPartition.Payload.tokens(Array(tokens.dropFirst(expectedPrefix)))
        for rank in ranks {
          expect(try rank.begin(id: id, tokens: tokens)) == expectedPrefix
          let step = try rank.step(id: id, prefill: true)
          payload = try step.forward(payload, position: expectedPrefix)
        }
        let full = try fixture.worker(0..<4)
        let expected = try scores(full.forward(.tokens(tokens), position: 0))
        let actual = try scores(payload)
        expect(actual.count) == expected.count
        for (value, target) in zip(actual, expected) {
          expect(value).to(beCloseTo(target, within: 0.0001))
        }
        var next = LlamaPartition.Payload.tokens([5])
        for rank in ranks {
          let step = try rank.step(id: id, prefill: false)
          next = try step.forward(next, position: tokens.count)
          try rank.finish(id: id)
        }
      }
    }
  }
}
