//
//  PairedBF16MemoryEstimateTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class PairedBF16MemoryEstimateTests: XCTestCase {
  private let target = Data(
    """
    {"model_type":"qwen2","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,
     "num_key_value_heads":1,"vocab_size":16,"intermediate_size":256,"dtype":"float32",
     "max_position_embeddings":256}
    """.utf8)
  private let draft = Data(
    """
    {"model_type":"qwen2","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":1,
     "num_key_value_heads":1,"vocab_size":16,"intermediate_size":128,"dtype":"float16"}
    """.utf8)

  func testCompressedTargetsReserveNativeDraftRows() throws {
    let selections = [
      ChatLoadOptions(draftModel: "/draft", kvBits: .four, parallel: 2),
      ChatLoadOptions(draftModel: "/draft", kvBits: .eight, parallel: 2),
      ChatLoadOptions(draftModel: "/draft", turboKV: true, parallel: 2),
    ]
    for options in selections {
      let estimate = try ChatMemoryEstimate.estimate(
        metadata: target,
        modelBytes: 1_000,
        contextLength: nil,
        options: options,
        draftBytes: 500,
        draftMetadata: draft)
      // Both slots retain a 256-row FP16 key and value cache in the draft.
      expect(estimate.draftCacheBytes) == 2 * 256 * 2 * 64 * 2
      expect(estimate.parallel) == 2
      expect(estimate.prefillBytes) > estimate.cacheBytes + estimate.draftCacheBytes
    }
  }

  func testPairedBF16ReservesBothCachesAndVerificationWorkspace() throws {
    let options = ChatLoadOptions(
      draftModel: "/draft",
      speculation: .standard,
      kvFormat: .bf16,
      promptCacheDiskMB: 4,
      prefillSize: 2)
    let modelBytes: Int64 = 1_000
    let draftBytes: Int64 = 500
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: target,
      modelBytes: modelBytes,
      contextLength: nil,
      options: options,
      draftBytes: draftBytes,
      draftMetadata: draft)
    let context: Int64 = 256
    let cachePerLayer = context * 2 * 64 * 2
    expect(estimate.contextLength) == Int(context)
    expect(estimate.kvBits) == 16
    expect(estimate.cacheBytes) == 2 * cachePerLayer
    expect(estimate.draftCacheBytes) == cachePerLayer

    // The target can verify two prompt rows and four proposals on the first forward.
    let targetHistory = context * 2 * 64 * 4 + 2 * cachePerLayer
    let targetRow = (128 + (2 + 2) * 64) * Int64(4)
    // Later draft forwards can consume two input tokens after a full acceptance.
    let draftHistory = context * 2 * 64 * 2 + cachePerLayer
    let draftRow = (64 + (1 + 2) * 64) * Int64(2)
    let retainedScores: Int64 = 4 * 16 * 4
    let draftWorkspace = draftHistory + 2 * draftRow + retainedScores
    let prefill = targetHistory + 6 * targetRow + draftWorkspace
    let decode = targetHistory + 5 * targetRow + draftWorkspace
    expect(estimate.prefillBytes) == prefill
    expect(estimate.decodeBytes) == decode
    expect(estimate.promptSnapshotBytes) == nil
    expect(estimate.historySnapshotBytes) == nil
    expect(estimate.totalBytes) == modelBytes + draftBytes + 3 * cachePerLayer + prefill
  }

  func testINT8ReservesScalesAndExpandedHistoryForBothModels() throws {
    let modelBytes: Int64 = 1_000
    let draftBytes: Int64 = 500
    let context: Int64 = 256
    let retainedScores: Int64 = 4 * 16 * 4
    let targetRow = (128 + (2 + 2) * 64) * Int64(4)
    let draftRow = (64 + (1 + 2) * 64) * Int64(2)
    let compressed = try ChatMemoryEstimate.estimate(
      metadata: target,
      modelBytes: modelBytes,
      contextLength: nil,
      options: ChatLoadOptions(
        draftModel: "/draft",
        speculation: .standard,
        kvFormat: .int8,
        promptCacheDiskMB: 4,
        prefillSize: 2),
      draftBytes: draftBytes,
      draftMetadata: draft)
    // Each key and value row stores 64 bytes and one Float32 scale.
    let scaledLayer = context * 2 * (64 + 4)
    expect(compressed.kvBits) == 8
    expect(compressed.cacheBytes) == 2 * scaledLayer
    expect(compressed.draftCacheBytes) == scaledLayer
    let expanded = context * 2 * 64 * 4
    let workspace = 2 * expanded + 3 * scaledLayer + retainedScores
    expect(compressed.prefillBytes) == workspace + 6 * targetRow + 2 * draftRow
  }
}
