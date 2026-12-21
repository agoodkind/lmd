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

  private func compareWithColdPrompt(
    _ output: LlamaPartition.Payload, tokens: [Int32], weights: [String: MLXArray]
  ) throws {
    let cold = try session(0..<2, weights: weights)
    let expected = try cold.forward(.tokens(tokens), position: 0)
    guard case .logits(let actual) = output, case .logits(let reference) = expected else {
      fail("The final rank must return logits.")
      return
    }
    expect(actual.count) == reference.count
    for (value, target) in zip(actual, reference) {
      expect(value).to(beCloseTo(target, within: 0.00001))
    }
  }

  func testPromptForksKeepIndependentHistoriesAfterDecode() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let source = try session(0..<2, weights: weights)
      let rank = source.rank
      let prompt: [Int32] = [1, 7, 3, 5]
      _ = try source.forward(.tokens(prompt), position: 0)
      _ = try source.forward(.tokens([8]), position: prompt.count)
      let short = try rank.fork(source, prefixLength: 2)
      let full = try rank.fork(source, prefixLength: prompt.count)
      let fresh = rank.makeSession()
      expect(fresh.position) == 0
      expect(source.promptLength) == prompt.count
      let changed = try short.prefill(.tokens([9, 6, 4]), position: 2)
      try compareWithColdPrompt(changed, tokens: [1, 7, 9, 6, 4], weights: weights)
      let longer = try full.prefill(.tokens([10, 2]), position: prompt.count)
      try compareWithColdPrompt(longer, tokens: prompt + [10, 2], weights: weights)
      let independent = try fresh.forward(.tokens([3, 6]), position: 0)
      try compareWithColdPrompt(independent, tokens: [3, 6], weights: weights)
      let continued = try source.forward(.tokens([11]), position: 5)
      try compareWithColdPrompt(continued, tokens: prompt + [8, 11], weights: weights)
      let decoded = try short.forward(.tokens([12]), position: 5)
      try compareWithColdPrompt(decoded, tokens: [1, 7, 9, 6, 4, 12], weights: weights)
    }
  }

  func testNativeRanksResumeACommonPrefixAndReplayTheLastPromptToken() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let first = try session(0..<1, weights: weights)
      let last = try session(1..<2, weights: weights)
      let prompt: [Int32] = [1, 7, 3, 5]
      let activation = try first.forward(.tokens(prompt), position: 0)
      _ = try last.forward(activation, position: 0)
      for offset in [0, 1, 3] {
        let sender = try first.rank.fork(first, prefixLength: offset)
        let receiver = try last.rank.fork(last, prefixLength: offset)
        let suffix = Array(prompt.dropFirst(offset))
        var sent: MLXArray?
        _ = try sender.prefill(
          tokens: suffix,
          length: suffix.count,
          position: offset,
          receive: { _ in throw UnexpectedTransfer() },
          send: { sent = $0 })
        let output = try receiver.prefill(
          tokens: nil,
          length: suffix.count,
          position: offset,
          receive: { _ in try XCTUnwrap(sent) },
          send: { _ in throw UnexpectedTransfer() })
        let logits = try XCTUnwrap(output)
        try compareWithColdPrompt(.logits(logits), tokens: prompt, weights: weights)
        expect(receiver.promptLength) == prompt.count
      }
    }
  }

  private struct UnexpectedTransfer: Error {}

  func testRejectsForeignRanksInvalidPrefixesAndSuffixesOutsidePrefill() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let source = try session(0..<2, weights: weights)
      let rank = source.rank
      _ = try source.forward(.tokens([1, 7, 3]), position: 0)
      _ = try source.forward(.tokens([8]), position: 3)
      let other = try session(0..<2, weights: weights)
      expect(try other.rank.fork(source, prefixLength: 2)).to(throwError())
      expect(try rank.fork(source, prefixLength: -1)).to(throwError())
      expect(try rank.fork(source, prefixLength: 4)).to(throwError())
      expect(try source.prefill(.tokens([9]), position: 4)).to(throwError())
      let resumed = try rank.fork(source, prefixLength: 2)
      expect(try resumed.forward(.tokens([5, 6]), position: 2)).to(throwError())
      expect(try resumed.prefill(.tokens([5]), position: 1)).to(throwError())
      let tooLong = [Int32](repeating: 1, count: rank.contextLength - 1)
      expect(try resumed.prefill(.tokens(tooLong), position: 2)).to(throwError())
      expect(resumed.position) == 2
      _ = try other.prepareTransfer(checkpoint: checkpoint, promptLength: 2, decodeSteps: nil)
      expect(try other.prefill(.tokens([1, 7]), position: 0)).to(throwError())
      _ = try other.forward(.tokens([1, 7]), position: 0)
      expect(try other.rank.fork(other, prefixLength: 1)).to(throwError())
    }
  }

}

// MARK: - LlamaPartitionCacheTests

extension LlamaPartitionCacheTests {
  func testInterleavedSessionsReuseTheLongestCompletedPrefix() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let rank = try session(0..<2, weights: weights).rank
      let sessions = LlamaPartition.Sessions(rank: rank)
      let prompt: [Int32] = [1, 3, 5]
      let second: [Int32] = [1, 3, 9, 7]
      expect(try sessions.begin(id: 0, tokens: prompt)) == 0
      let initial = try sessions.step(id: 0, prefill: true)
      _ = try initial.forward(.tokens(prompt), position: 0)
      expect(try sessions.begin(id: 1, tokens: second)) == 0
      let overlapping = try sessions.step(id: 1, prefill: true)
      _ = try overlapping.forward(.tokens(second), position: 0)
      let decoding = try sessions.step(id: 0, prefill: false)
      let decoded = try decoding.forward(.tokens([6]), position: 3)
      try compareWithColdPrompt(decoded, tokens: prompt + [6], weights: weights)
      try sessions.finish(id: 0)

      expect(try sessions.begin(id: 2, tokens: prompt + [6, 2])) == 3
      expect(try sessions.begin(id: 3, tokens: prompt)) == 2
      try sessions.finish(id: 1)
      expect(try sessions.begin(id: 4, tokens: prompt + [6, 2])) == 3
      expect(try sessions.begin(id: 5, tokens: [1])) == 0
      let reused = try sessions.step(id: 2, prefill: true)
      let resumed = try reused.forward(.tokens([6, 2]), position: 3)
      try compareWithColdPrompt(resumed, tokens: prompt + [6, 2], weights: weights)
      let replay = try sessions.step(id: 3, prefill: true)
      let exact = try replay.forward(.tokens([5]), position: 2)
      try compareWithColdPrompt(exact, tokens: prompt, weights: weights)
      try sessions.finish(id: 3, retain: false)
      expect(try sessions.begin(id: 3, tokens: second + [8])) == second.count
    }
  }

  func testPromptExtensionsPreserveOtherConversationsUntilEviction() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let rank = try session(0..<2, weights: weights).rank
      let sessions = LlamaPartition.Sessions(rank: rank)
      let first: [Int32] = [1, 7, 3]
      let second: [Int32] = [2, 9, 5]
      let turns: [([Int32], Int)] = [
        (first, 0), (second, 0), (first + [8], 3), (second + [9], 3),
        (first + [8], 3), ([4, 6], 0), (first + [8, 10], 4), (second, 0),
      ]
      for (tokens, expected) in turns {
        let prefix = try sessions.begin(id: 0, tokens: tokens)
        expect(prefix) == expected
        let step = try sessions.step(id: 0, prefill: true)
        let reply = try step.forward(.tokens(Array(tokens.dropFirst(prefix))), position: prefix)
        try compareWithColdPrompt(reply, tokens: tokens, weights: weights)
        try sessions.finish(id: 0)
      }
    }
  }

  func testSessionsRejectStaleCommandsAndInconsistentPrompts() throws {
    try Device.withDefaultDevice(.cpu) {
      let rank = try session(0..<2, weights: tinyWeights()).rank
      let sessions = LlamaPartition.Sessions(rank: rank)
      expect(try sessions.begin(id: -1, tokens: [1])).to(throwError())
      expect(try sessions.begin(id: 0, tokens: [])).to(throwError())
      expect(try sessions.begin(id: 0, tokens: [24])).to(throwError())
      let long = [Int32](repeating: 1, count: rank.contextLength + 1)
      expect(try sessions.begin(id: 0, tokens: long)).to(throwError())
      expect(try sessions.begin(id: 0, tokens: [1, 2])) == 0
      expect(try sessions.begin(id: 0, tokens: [1])).to(throwError())
      expect(try sessions.finish(id: 0)).to(throwError())
      expect(try sessions.step(id: 0, prefill: false)).to(throwError())
      let initial = try sessions.step(id: 0, prefill: true)
      expect(try initial.forward(.tokens([1, 3]), position: 0)).to(throwError())
      expect(try initial.forward(.tokens([1, 2]), position: 1)).to(throwError())
      _ = try initial.forward(.tokens([1, 2]), position: 0)
      expect(try sessions.step(id: 0, prefill: true)).to(throwError())
      try sessions.finish(id: 0)
      expect(try sessions.step(id: 0, prefill: false)).to(throwError())
      expect(try sessions.finish(id: 0)).to(throwError())
    }
  }

  private func rejectWrongLength(
    _ receiver: LlamaPartition.WorkerStep, length: Int, position: Int, tensor: MLXArray
  ) {
    expect(
      try receiver.forward(
        tokens: nil,
        length: length,
        position: position,
        receive: { _ in
          fail("The worker requested a tensor with the wrong length.")
          return tensor
        },
        send: { _ in throw UnexpectedTransfer() })
    ).to(throwError())
  }

  func testNativeSessionStepsValidateTokensAndLengthBeforeTransfer() throws {
    try Device.withDefaultDevice(.cpu) {
      let weights = try tinyWeights()
      let first = try LlamaPartition.Sessions(rank: session(0..<1, weights: weights).rank)
      let last = try LlamaPartition.Sessions(rank: session(1..<2, weights: weights).rank)
      let red: [Int32] = [1, 7, 3]
      let blue: [Int32] = [2, 9, 5]
      for (prompt, offset) in [(red, 0), (blue, 0), (red, 2), (blue, 2)] {
        expect(try first.begin(id: offset, tokens: prompt)) == offset
        expect(try last.begin(id: offset, tokens: prompt)) == offset
        let sender = try first.step(id: offset, prefill: true)
        let receiver = try last.step(id: offset, prefill: true)
        let suffix = Array(prompt.dropFirst(offset))
        var sent: MLXArray?
        let wrong = [Int32](repeating: 2, count: suffix.count)
        expect(
          try sender.forward(
            tokens: wrong,
            length: suffix.count,
            position: offset,
            receive: { _ in throw UnexpectedTransfer() },
            send: { sent = $0 })
        ).to(throwError())
        expect(sent?.shape) == nil
        _ = try sender.forward(
          tokens: suffix,
          length: suffix.count,
          position: offset,
          receive: { _ in throw UnexpectedTransfer() },
          send: { sent = $0 })
        let tensor = try XCTUnwrap(sent)
        rejectWrongLength(receiver, length: suffix.count + 1, position: offset, tensor: tensor)
        let output = try receiver.forward(
          tokens: nil,
          length: suffix.count,
          position: offset,
          receive: { _ in tensor },
          send: { _ in throw UnexpectedTransfer() })
        let logits = try XCTUnwrap(output)
        try compareWithColdPrompt(.logits(logits), tokens: prompt, weights: weights)
        try first.finish(id: offset)
        try last.finish(id: offset)
      }
    }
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
