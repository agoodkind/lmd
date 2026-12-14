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
    expect(reduced.prefillBytes - full.prefillBytes) == 2 * 8 * 8 * 4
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
