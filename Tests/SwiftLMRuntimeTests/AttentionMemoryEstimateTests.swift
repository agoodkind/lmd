//
//  AttentionMemoryEstimateTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class AttentionMemoryEstimateTests: XCTestCase {
  func testActiveDiskStorageKeepsOneTilePerLayerAndAccountsForTheOffsetIndex() throws {
    let options = ChatLoadOptions(activeKVDiskMB: 8, prefillSize: 64)
    func estimate(_ length: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: ChatMemoryFixtures.dense, modelBytes: 1, contextLength: length, options: options)
    }
    let first = try estimate(256)
    let long = try estimate(8_192)
    expect(first.cacheBytes) == 2 * 256 * 64 * 2
    expect(long.cacheBytes - first.cacheBytes) == 2 * 31 * 8
    expect(long.prefillBytes) == first.prefillBytes
    expect(long.decodeBytes) == first.decodeBytes
    expect(long.promptSnapshotBytes) == nil
    expect(long.historySnapshotBytes) == nil
    let native = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.dense, modelBytes: 1, contextLength: 8_192)
    expect(long.totalBytes) < native.totalBytes
    expect(
      try ChatMemoryEstimate.estimate(
        metadata: ChatMemoryFixtures.hybrid, modelBytes: 1, contextLength: 8_192, options: options)
    ).to(throwError())
  }

  func testActiveDiskReservationCoversMeasuredQwen2PrefillPeaks() throws {
    let metadata = Data(
      """
      {"model_type":"qwen2","dtype":"float16","hidden_size":512,"intermediate_size":1024,
       "num_attention_heads":8,"num_key_value_heads":2,"num_hidden_layers":4,"vocab_size":288}
      """.utf8)
    // MLX peaks on an M5 Max with a 1,024-token prompt and four generated tokens.
    let peaks: [(Int, Int64)] = [
      (32, 20_900_820), (64, 22_382_408), (128, 24_232_941),
      (256, 25_020_268), (512, 28_886_940), (1_024, 36_620_284),
    ]
    for (step, peak) in peaks {
      let estimate = try ChatMemoryEstimate.estimate(
        metadata: metadata,
        modelBytes: 18_443_774,
        contextLength: 16_384,
        options: ChatLoadOptions(activeKVDiskMB: 64, prefillSize: step))
      expect(estimate.totalBytes) >= peak
    }
  }

  func testQwen2UsesTheProjectionWidthEvenWhenMetadataSuppliesAnotherWidth() throws {
    let dense = try XCTUnwrap(String(data: ChatMemoryFixtures.dense, encoding: .utf8))
    func estimate(_ fields: String) throws -> ChatMemoryEstimate {
      let source = dense.replacingOccurrences(of: #""llama""#, with: fields)
      return try ChatMemoryEstimate.estimate(
        metadata: Data(source.utf8),
        modelBytes: 1,
        contextLength: 512,
        options: ChatLoadOptions(activeKVDiskMB: 8))
    }
    let derived = try estimate(#""qwen2""#)
    expect(try estimate(#""qwen2","head_dim":16"#)) == derived
  }

  func testMissingPrecisionReservesFloat32ForDiskAttention() throws {
    let metadata = Data(
      """
      {"model_type":"qwen2","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,
       "num_key_value_heads":1,"vocab_size":128,"max_position_embeddings":525}
      """.utf8)
    let options = ChatLoadOptions(activeKVDiskMB: 1)
    let result = try ChatMemoryEstimate.estimate(
      metadata: metadata, modelBytes: 1, contextLength: nil, options: options)
    expect(result.kvBits) == 32
    expect(result.cacheBytes) == 262_144 + 32
    expect(ModelLoadConfig(chat: options, memoryEstimate: result).chatContextLength) == 525
  }

  func testActiveDiskStorageRejectsQwen3OnlyWhenSlidingWindowsApply() throws {
    let dense = try XCTUnwrap(String(data: ChatMemoryFixtures.dense, encoding: .utf8))
    func estimate(_ enabled: Bool) throws -> ChatMemoryEstimate {
      let window = #""use_sliding_window":\#(enabled),"sliding_window":128,"max_window_layers":1"#
      let source = dense.replacingOccurrences(of: #""llama""#, with: #""qwen3",\#(window)"#)
      return try ChatMemoryEstimate.estimate(
        metadata: Data(source.utf8),
        modelBytes: 1,
        contextLength: 512,
        options: ChatLoadOptions(activeKVDiskMB: 8))
    }
    expect(try estimate(false).cacheBytes) > 0
    expect(try estimate(true)).to(throwError())
  }

  func testExplicitAttentionPrecisionUsesNativeHeadDimensionsAndScaleCounts() throws {
    let dense = try XCTUnwrap(String(data: ChatMemoryFixtures.dense, encoding: .utf8))
    func estimate(_ model: String, _ format: ChatLoadOptions.KVFormat) throws -> ChatMemoryEstimate
    {
      let source = dense.replacingOccurrences(of: "llama", with: model)
      return try ChatMemoryEstimate.estimate(
        metadata: Data(source.utf8),
        modelBytes: 1,
        contextLength: 257,
        options: ChatLoadOptions(kvFormat: format))
    }
    let signed = try estimate("qwen2", .int8)
    let bf16 = try estimate("qwen3", .bf16)
    // Each layer stores two 32-wide vectors. Signed INT8 adds one FP32 scale per vector.
    expect(signed.cacheBytes) == 512 * 2 * (64 + 8)
    expect(signed.promptSnapshotBytes) == 256 * 2 * (64 + 8)
    expect(signed.kvBits) == 8
    expect(bf16.cacheBytes) == 512 * 2 * 128
    expect(bf16.promptSnapshotBytes) == 256 * 2 * 128
    expect(bf16.kvBits) == 16
    expect(try estimate("llama", .bf16)).to(throwError())
    expect(try estimate("qwen2", .nvfp4)).to(throwError())
  }

  func testStoredQwen3AttentionReservesUnfusedScores() throws {
    let metadata = Data(
      """
      {"model_type":"qwen3","dtype":"bfloat16","hidden_size":1024,"num_hidden_layers":1,
      "num_attention_heads":8,"num_key_value_heads":1,"head_dim":256,"vocab_size":32000,
      "intermediate_size":3584,"max_position_embeddings":16384}
      """.utf8)
    let scores: Int64 = 256 * 8 * 16_128 * 2
    for format in [ChatLoadOptions.KVFormat.bf16, .int8] {
      let result = try ChatMemoryEstimate.estimate(
        metadata: metadata,
        modelBytes: 1_000,
        contextLength: 16_384,
        options: .init(kvFormat: format, prefillSize: 256))
      expect(result.prefillBytes) >= scores
    }
  }

  func testQwen4SignedAttentionKeepsTheIndexAndSeparatesRecurrentPrecision() throws {
    let result = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.hybrid,
      modelBytes: 1,
      contextLength: 257,
      options: ChatLoadOptions(kvFormat: .int8, stateFormat: .bf16))
    let fixed: Int64 = 840 - 256
    let row: Int64 = 16 + 8 + 32
    expect(result.cacheBytes) == fixed + 512 * row
    expect(result.promptSnapshotBytes) == fixed + 256 * row
  }

  func testPreemptibleSlotsCanRetainInheritedCheckpointsAfterEviction() throws {
    func estimate(_ enabled: Bool) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: ChatMemoryFixtures.hybrid,
        modelBytes: 1_000,
        contextLength: 1_024,
        options: .init(parallel: 2, preemption: enabled))
    }
    let ordinary = try estimate(false)
    let preemptible = try estimate(true)
    // Each active prompt can inherit four states instead of creating one cold anchor.
    // Each of two paused prompts can also retain four states after eviction.
    let additional: Int64 = (2 * 3 + 2 * 4) * 840
    expect(preemptible.prefillBytes - ordinary.prefillBytes) == additional
  }

  func testRecurrentStatePrecisionPreservesConvolutionAndAttentionHistory() throws {
    let full = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.hybrid, modelBytes: 1, contextLength: 257)
    let reduced = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.hybrid,
      modelBytes: 1,
      contextLength: 257,
      options: ChatLoadOptions(stateFormat: .bf16, promptCacheEntries: 2))
    // One recurrent layer has two 8-by-8 matrices. BF16 saves two bytes per entry.
    expect(full.cacheBytes - reduced.cacheBytes) == 2 * 8 * 8 * 2
    // Each slot expands the current matrix to FP32 during the update.
    // The temporary checkpoint also saves two bytes per recurrent element during prefill.
    expect(reduced.prefillBytes - full.prefillBytes) == 2 * 8 * 8 * (4 - 2)
    expect(reduced.decodeBytes - full.decodeBytes) == 2 * 8 * 8 * 4
    let state: Int64 = 840 - 256
    expect(reduced.promptSnapshotBytes) == 2 * (256 * 64 + state)
    expect(reduced.historySnapshotBytes) == 2 * 5 * state
  }

  func testNVFP4PreservesTheIndexerAndEstimatesThePackedAttentionAndScales() throws {
    let source = try XCTUnwrap(String(data: ChatMemoryFixtures.hybrid, encoding: .utf8))
    let wide = source.replacingOccurrences(of: #""head_dim":8"#, with: #""head_dim":32"#)
    func estimate(_ metadata: Data) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: metadata,
        modelBytes: 1,
        contextLength: 257,
        options: ChatLoadOptions(kvFormat: .nvfp4))
    }
    let result = try estimate(Data(wide.utf8))
    // Each K/V pair adds 32 packed bytes, four scales and 32 bytes of indexer state.
    expect(result.kvBits) == 4
    expect(result.cacheBytes) == 840 + 512 * (32 + 4 + 32)
    expect(result.promptSnapshotBytes) == 840 + 256 * (32 + 4 + 32)
    expect(try estimate(ChatMemoryFixtures.hybrid)).to(throwError())
    expect(try estimate(ChatMemoryFixtures.dense)).to(throwError())
  }

  func testNVFP4ReservesPrefillWorkspaceAndForwardsTheModelLimit() throws {
    let source = try XCTUnwrap(String(data: ChatMemoryFixtures.hybrid, encoding: .utf8))
    let options = ChatLoadOptions(kvFormat: .nvfp4)
    func estimate(_ width: Int) throws -> ChatMemoryEstimate {
      let model = source.replacingOccurrences(
        of: #""head_dim":8"#, with: #""head_dim":\#(width),"max_position_embeddings":32768"#)
      return try ChatMemoryEstimate.estimate(
        metadata: Data(model.utf8), modelBytes: 1, contextLength: nil, options: options)
    }
    let plain = try estimate(32)
    let config = ModelLoadConfig(chat: options, memoryEstimate: plain)
    expect(config.chatContextLength) == 32_768
    // Unfused attention saves scores for both query heads. Fused prefill expands K/V.
    let indexScores: Int64 = 512 * 2 * 16_384 * 4
    expect(plain.prefillBytes) >= indexScores + 512 * 2 * 32_768 * 2
    expect(try estimate(128).prefillBytes) >= indexScores + 2 * 128 * 32_768 * 2
  }

  func testRecurrentDiskSnapshotsRequireTextExecutionOnVisionModels() throws {
    let source = try XCTUnwrap(String(data: ChatMemoryFixtures.hybrid, encoding: .utf8))
    let vision = source.replacingOccurrences(
      of: #""text_config":"#, with: #""vision_config":{},"text_config":"#)
    func estimate(_ textOnly: Bool) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: Data(vision.utf8),
        modelBytes: 1,
        contextLength: 512,
        options: ChatLoadOptions(
          languageOnly: textOnly, stateFormat: .bf16, promptCacheDiskMB: 1))
    }
    expect(try estimate(false)).to(throwError())
    expect(try estimate(true).cacheBytes) > 0
  }
}
