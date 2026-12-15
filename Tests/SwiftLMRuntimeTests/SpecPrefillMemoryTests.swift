//
//  SpecPrefillMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class SpecPrefillMemoryTests: XCTestCase {
  func testSpecPrefillBudgetsDraftLookaheadAndChecksVocabulary() throws {
    func metadata(_ count: Int) -> Data {
      Data(
        """
        {"model_type":"qwen2","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,
         "num_key_value_heads":1,"vocab_size":\(count),"intermediate_size":128,
         "dtype":"float16","max_position_embeddings":16384}
        """.utf8)
    }
    let options = ChatLoadOptions(prefillBackend: .specPrefill, draftModel: "draft", prefillSize: 8)
    func estimate(_ count: Int, limit: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: metadata(128),
        modelBytes: 1_000,
        contextLength: limit,
        options: options,
        draftBytes: 500,
        draftMetadata: metadata(count))
    }
    let result = try estimate(128, limit: 10_240)
    // The draft needs one more 256-token page for its eight lookahead steps.
    expect(result.cacheBytes) == 10_240 * 256
    expect(result.promptSnapshotBytes) == 10_239 * 256
    expect(result.historySnapshotBytes) == 256
    expect(result.draftCacheBytes) == 10_496 * 256
    expect(result.prefillBytes) > 10_240 * 2 * 8 * 4
    expect(try estimate(129, limit: 10_240)).to(throwError())
    expect(try estimate(128, limit: 8_193)).to(throwError())
  }

  func testSpecPrefillAcceptsSlidingLayersOnlyInMixedScorers() throws {
    func metadata(_ fullLayers: Int) -> Data {
      Data(
        """
        {"model_type":"qwen3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,
         "num_key_value_heads":1,"head_dim":32,"vocab_size":288,"intermediate_size":128,
         "dtype":"float16","max_position_embeddings":16384,"use_sliding_window":true,
         "sliding_window":128,"max_window_layers":\(fullLayers)}
        """.utf8)
    }
    func estimate(target: Int, scorer: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: metadata(target),
        modelBytes: 1_000,
        contextLength: 10_240,
        options: .init(prefillBackend: .specPrefill, draftModel: "scorer"),
        draftBytes: 500,
        draftMetadata: metadata(scorer))
    }
    expect(try estimate(target: 2, scorer: 1).draftCacheBytes) > 0
    expect(try estimate(target: 1, scorer: 2)).to(throwError())
    expect(try estimate(target: 2, scorer: 0)).to(throwError())
  }

  func testOnlyTheSpecPrefillTargetStagesRecurrentCheckpoints() throws {
    let hybrid = Data(
      """
      {"model_type":"qwen3_5","hidden_size":64,"num_hidden_layers":2,
       "num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,
       "vocab_size":288,"intermediate_size":128,"dtype":"bfloat16",
       "max_position_embeddings":16384,"full_attention_interval":2,
       "linear_num_key_heads":1,"linear_num_value_heads":2,
       "linear_key_head_dim":256,"linear_value_head_dim":256,"linear_conv_kernel_dim":4}
      """.utf8)
    let dense = Data(
      """
      {"model_type":"qwen3_5_text","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,
       "num_key_value_heads":1,"vocab_size":288,"intermediate_size":128,
       "dtype":"bfloat16","max_position_embeddings":16384,"full_attention_interval":1}
      """.utf8)
    func estimate(_ target: Data, _ scorer: Data) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: target,
        modelBytes: 1_000,
        contextLength: 10_240,
        options: .init(prefillBackend: .specPrefill, draftModel: "scorer", prefillSize: 8),
        draftBytes: 500,
        draftMetadata: scorer)
    }
    let states: Int64 = 4 * 2 * 256 * 256 * 4
    expect(try estimate(hybrid, dense).prefillBytes) > states
    expect(try estimate(dense, hybrid).prefillBytes) < states
  }

  func testSpecPrefillReservesHybridHistoryAndRequiresAttentionInBothModels() throws {
    func metadata(_ family: String, interval: Int) -> Data {
      Data(
        """
        {"model_type":"\(family)","text_config":{
          "model_type":"\(family)_text","hidden_size":64,"num_hidden_layers":2,
          "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,
          "vocab_size":288,"intermediate_size":128,"dtype":"float16",
          "max_position_embeddings":16384,"full_attention_interval":\(interval),
          "linear_num_key_heads":1,"linear_num_value_heads":2,
          "linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4}}
        """.utf8)
    }
    func estimate(_ target: Data, _ scorer: Data, limit: Int = 10_240, step: Int = 8) throws
      -> ChatMemoryEstimate
    {
      try ChatMemoryEstimate.estimate(
        metadata: target,
        modelBytes: 1_000,
        contextLength: limit,
        options: .init(prefillBackend: .specPrefill, draftModel: "scorer", prefillSize: step),
        draftBytes: 500,
        draftMetadata: scorer)
    }
    let target = metadata("qwen3_5", interval: 2)
    let scorer = metadata("qwen3_8", interval: 2)
    let result = try estimate(target, scorer)
    // One recurrent layer keeps three convolution rows and two FP32 state matrices.
    let recurrent: Int64 = 3 * 128 * 2 + 2 * 32 * 32 * 4
    let attentionRow: Int64 = 2 * 32 * 2
    expect(result.cacheBytes) == 10_240 * attentionRow + recurrent
    expect(result.draftCacheBytes) == 10_496 * attentionRow + recurrent
    expect(result.promptSnapshotBytes) == 10_239 * attentionRow + recurrent
    // After 21 full chunks, the last 248 rows leave eight slots for nine more positions.
    let partial = try estimate(target, scorer, limit: 8_314, step: 384)
    expect(partial.draftCacheBytes) == 8_576 * attentionRow + recurrent
    let scores: Int64 = 384 * 8_314 * 2 * 2
    expect(partial.prefillBytes) > scores
    let recurrentOnly = metadata("qwen3_5", interval: 3)
    expect(try estimate(recurrentOnly, scorer)).to(throwError())
    expect(try estimate(target, recurrentOnly)).to(throwError())
    let json = try XCTUnwrap(String(data: scorer, encoding: .utf8))
    let mismatched = Data(json.replacingOccurrences(of: "qwen3_8_text", with: "qwen3_5_text").utf8)
    expect(try estimate(target, mismatched)).to(throwError())
    let wrappedText = metadata("qwen3_5_text", interval: 2)
    expect(try estimate(wrappedText, scorer)).to(throwError())
  }
}
