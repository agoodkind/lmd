//
//  AffineLlamaMemoryTests.swift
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

final class AffineLlamaMemoryTests: XCTestCase {
  private let target = Data(
    """
    {"model_type":"llama","hidden_size":960,"intermediate_size":2560,"vocab_size":49152,
     "num_hidden_layers":32,"num_attention_heads":15,"num_key_value_heads":5,
     "torch_dtype":"bfloat16","tie_word_embeddings":true,"quantization":{"bits":4,"group_size":64}}
    """.utf8)
  private let draft = Data(
    """
    {"model_type":"llama","hidden_size":576,"intermediate_size":1536,"vocab_size":49152,
     "num_hidden_layers":30,"num_attention_heads":9,"num_key_value_heads":3,
     "torch_dtype":"bfloat16","tie_word_embeddings":true,"quantization":{"bits":4,"group_size":64}}
    """.utf8)

  func testSmolLMPrefillIncludesPendingMetalInputsAndSplitKBuffers() throws {
    let ordinary = try ChatMemoryEstimate.estimate(
      metadata: target, modelBytes: 207_124_162, contextLength: 2_048)
    let speculative = try ChatMemoryEstimate.estimate(
      metadata: target,
      modelBytes: 207_124_162,
      contextLength: 2_048,
      options: ChatLoadOptions(draftModel: "/draft"),
      draftBytes: 79_215_554,
      draftMetadata: draft)
    expect(ordinary.allocatorPaddingBytes) == 15_478_974
    expect(speculative.allocatorPaddingBytes) == 17_422_204
    // Each 512-token layer needs 13,565,952 activation bytes and 8 MiB of partial sums.
    // The embedding gather and existing attention history overlap the forward pass.
    let chunk: Int64 = 32 * (13_565_952 + 8_388_608) + 1_341_440
    expect(ordinary.prefillBytes) == chunk + 86_507_520
    expect(speculative.prefillBytes) == ordinary.prefillBytes
    expect(ordinary.promptSnapshotBytes) == 83_845_120
    expect(speculative.promptSnapshotBytes) == ordinary.promptSnapshotBytes
    expect(speculative.historySnapshotBytes) == 40_960
    expect(speculative.draftCacheBytes) == 47_185_920
    expect(ordinary.totalBytes) == 1_180_770_176
    expect(speculative.totalBytes) == 1_309_114_880
  }

  func testLargerDraftKeepsPreviousHistoryDuringPrefill() throws {
    func estimate(entries: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: draft,
        modelBytes: 79_215_554,
        contextLength: 2_048,
        options: .init(draftModel: "/larger", promptCacheEntries: entries),
        draftBytes: 207_124_162,
        draftMetadata: target)
    }
    let single = try estimate(entries: 1)
    let double = try estimate(entries: 2)
    let larger = try ChatMemoryEstimate.estimate(
      metadata: target, modelBytes: 207_124_162, contextLength: 2_048)
    expect(single.prefillBytes) == larger.prefillBytes
    expect(double.totalBytes - single.totalBytes) == single.cacheBytes
  }

  func testSmallerPrefillCanUseMoreSplitKStorageThanTheMaximumChunk() throws {
    func estimate(_ step: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: draft,
        modelBytes: 79_215_554,
        contextLength: 2_048,
        options: .init(prefillSize: step))
    }
    let smaller = try estimate(288)
    let larger = try estimate(512)
    expect(larger.prefillBytes) >= smaller.prefillBytes
    expect(larger.decodeBytes) == smaller.decodeBytes
    expect(try estimate(32).prefillBytes) < smaller.prefillBytes
  }
}
