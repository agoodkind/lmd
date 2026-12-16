//
//  DFlashMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class DFlashMemoryTests: XCTestCase {
  // Qwen3.5-0.8B and Moonlight556/Qwen3.5-0.8B-DFlash.
  private let target = Data(
    """
    {"model_type":"qwen3_5","text_config":{
      "model_type":"qwen3_5_text","dtype":"bfloat16","hidden_size":1024,"vocab_size":248320,
      "num_hidden_layers":24,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":256,
      "max_position_embeddings":262144,"intermediate_size":3584,"full_attention_interval":4,
      "linear_num_value_heads":16,"linear_num_key_heads":16,"linear_conv_kernel_dim":4,
      "linear_value_head_dim":128,"linear_key_head_dim":128}}
    """.utf8)
  private let draft = """
    {"architectures":["DFlashDraftModel"],"model_type":"qwen3","dtype":"bfloat16",
     "num_hidden_layers":5,"hidden_size":1024,"vocab_size":248320,"num_target_layers":24,
     "num_attention_heads":8,"num_key_value_heads":2,"head_dim":256,"intermediate_size":3584,
     "max_position_embeddings":262144,"block_size":16,"rms_norm_eps":1e-6,
     "rope_parameters":{"rope_type":"default","rope_theta":10000000},
     "layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"],
     "dflash_config":{"causal_head":false,"target_layer_ids":[3,7,11,15,19],"mask_token_id":248077}}
    """

  private func estimate(
    length: Int?,
    slots: Int = 1,
    metadata: String? = nil,
    preemption: Bool = false,
    step: Int? = nil
  ) throws -> ChatMemoryEstimate {
    try ChatMemoryEstimate.estimate(
      metadata: target,
      modelBytes: 625_229_487,
      contextLength: length,
      options: .init(
        draftModel: "/math",
        speculation: .dflash,
        prefillSize: step,
        parallel: slots,
        preemption: preemption),
      draftBytes: 173_050_824,
      draftMetadata: Data((metadata ?? draft).utf8))
  }

  func testFullAttentionDraftRetainsAllKeysAndTextCompletionSnapshots() throws {
    let short = try estimate(length: 512)
    let full = try estimate(length: 2_048)
    let parallel = try estimate(length: 2_048, slots: 2)
    // Each token needs a BF16 key and value for two heads of width 256 in five layers.
    let row: Int64 = 10_240
    expect(short.draftCacheBytes) == 512 * row
    expect(full.draftCacheBytes) == 2_048 * row
    expect(full.draftBytes) == 173_050_824
    expect(full.parallel) == 1
    expect(full.isLowerBound) == false
    // Text completions use the target without the draft's captured features.
    let ordinary = try ChatMemoryEstimate.estimate(
      metadata: target, modelBytes: full.modelBytes, contextLength: 2_048)
    let prompt = try XCTUnwrap(ordinary.promptSnapshotBytes)
    let history = try XCTUnwrap(ordinary.historySnapshotBytes)
    expect(full.promptSnapshotBytes) == prompt
    expect(full.historySnapshotBytes) == history
    // At 512 tokens the text checkpoint costs more than the draft cache and captures.
    let shortText = try ChatMemoryEstimate.estimate(
      metadata: target, modelBytes: short.modelBytes, contextLength: 512)
    expect(short.prefillBytes + short.draftCacheBytes) == shortText.prefillBytes
    // At 2,048 tokens the draft captures and target attention need more memory.
    expect(full.prefillBytes) == 335_544_320
    expect(full.decodeBytes) >= 15 * 248_320 * 4
    expect(parallel.draftCacheBytes) == 2 * full.draftCacheBytes
    let shared = full.modelBytes + full.draftBytes + prompt + history
    expect(parallel.totalBytes - shared) == 2 * (full.totalBytes - shared)
    let automatic = try estimate(length: nil)
    expect(automatic.contextLength) == 262_144
    expect(automatic.draftCacheBytes) == 262_144 * row
    expect(automatic.prefillBytes) > full.prefillBytes
  }

  func testQwen35DFlashReservesUnalignedTargetCacheGrowth() throws {
    let row: Int64 = 6 * 2 * 2 * 256 * 2
    let ordinary = try ChatMemoryEstimate.estimate(
      metadata: target, modelBytes: 625_229_487, contextLength: 512)
    // The last nine tokens of a 509-token prompt add a full page at offset 500.
    let chunked = try estimate(length: 512, preemption: true, step: 250)
    let minimum = ordinary.cacheBytes + (756 - 512) * row
    expect(chunked.cacheBytes) >= 3 * minimum
    // Two 384-token chunks allocate 896 rows. At offset 768, another 257 tokens add 512 rows.
    let wide = try estimate(length: 1_026, step: 384)
    expect(wide.cacheBytes) >= ordinary.cacheBytes + (1_408 - 512) * row
    // Partial acceptance can also start a new verification block inside a page.
    let aligned = try estimate(length: 512)
    expect(aligned.cacheBytes) == ordinary.cacheBytes + 255 * row
  }

  func testQwen35DFlashReservesTwoSuspendedRequests() throws {
    let active = try estimate(length: 512)
    let preemptible = try estimate(length: 512, preemption: true)
    expect(preemptible.cacheBytes) == 3 * active.cacheBytes
    expect(preemptible.draftCacheBytes) == 3 * active.draftCacheBytes
    let features: Int64 = 512 * 5 * 1_024 * 2
    let ids: Int64 = 512 * (8 + 4)
    let masksAndPredictions: Int64 = 248_320 + (15 + 16) * 4
    let retained = features + ids + masksAndPredictions
    expect(preemptible.prefillBytes - active.prefillBytes) == 2 * retained
    expect(preemptible.decodeBytes - active.decodeBytes) == 2 * retained
    let suspended = active.cacheBytes + active.draftCacheBytes + retained
    expect(preemptible.totalBytes - active.totalBytes) == 2 * suspended
  }

  func testDFlashPreemptionReservesTextCheckpointsOnlyAcrossPrefillSteps() throws {
    func estimate(step: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: ChatMemoryFixtures.hybrid,
        modelBytes: 1_000,
        contextLength: 9,
        options: ChatLoadOptions(
          speculation: .dflash2, prefillSize: step, parallel: 2, preemption: true),
        draftBytes: 500,
        draftMetadata: ChatMemoryFixtures.draft)
    }
    // A nine-token context permits eight prompt tokens and one reply token.
    let single = try estimate(step: 8)
    expect(single.prefillBytes) == 4_816
    expect(single.decodeBytes) == 4_304
    let chunked = try estimate(step: 4)
    // Two active requests need 768 bytes each. All four can retain four 840-byte states.
    expect(chunked.draftCacheBytes) == 1_024
    expect(chunked.prefillBytes + chunked.draftCacheBytes) == 14_976
    expect(chunked.decodeBytes) == 9_936
  }

  func testHybridReservationsCoverMeasuredColdPromptPeaks() throws {
    // The 8-bit Qwen3.5 0.8B target and 4-bit scorer share the same text dimensions.
    let ordinary = try ChatMemoryEstimate.estimate(
      metadata: target,
      modelBytes: 1_027_974_615,
      contextLength: 10_240,
      options: .init(languageOnly: true, prefillSize: 512))
    let sparse = try ChatMemoryEstimate.estimate(
      metadata: target,
      modelBytes: ordinary.modelBytes,
      contextLength: 10_240,
      options: .init(
        prefillBackend: .specPrefill, languageOnly: true, draftModel: "scorer", prefillSize: 512),
      draftBytes: 652_027_143,
      draftMetadata: target)
    expect(ordinary.totalBytes) >= 2_391_753_290
    expect(sparse.totalBytes) >= 2_694_051_272
    func stored(_ format: ChatLoadOptions.KVFormat) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: target,
        modelBytes: ordinary.modelBytes,
        contextLength: 10_240,
        options: .init(languageOnly: true, kvFormat: format, prefillSize: 512))
    }
    let signed = try stored(.int8)
    expect(try stored(.bf16).totalBytes) >= 2_364_490_968
    expect(signed.totalBytes) >= 2_286_339_178
    expect(signed.cacheBytes) < ordinary.cacheBytes
    expect(signed.prefillBytes) > ordinary.prefillBytes
  }

  func testDraftCanUseLastDecoderLayer() throws {
    let last = draft.replacingOccurrences(of: "[3,7,11,15,19]", with: "[3,7,11,15,23]")
    let estimate = try estimate(length: 2_048, metadata: last)
    expect(estimate.draftCacheBytes) > 0
  }

  func testIncompatibleDraftMetadataFailsBeforeAdmission() throws {
    for (old, replacement) in [
      ("DFlashDraftModel", "DFlash2DraftModel"),
      (#""dtype":"bfloat16""#, #""dtype":"bfloat16","hidden_act":"gelu""#),
      (#""rope_type":"default""#, #""rope_type":"yarn""#),
      (#""hidden_size":1024"#, #""hidden_size":2048"#),
      (#""vocab_size":248320"#, #""vocab_size":248319"#),
      (#""num_target_layers":24"#, #""num_target_layers":25"#),
      (#""causal_head":false"#, #""causal_head":true"#),
      ("[3,7,11,15,19]", "[3,7,11,15,24]"),
      ("[3,7,11,15,19]", "[3,7,11,15,15]"),
      ("248077", "248320"),
      ("full_attention", "sliding_attention"),
      (#""block_size":16"#, #""block_size":1"#),
      ("262144", "1024"),
    ] {
      let changed = draft.replacingOccurrences(of: old, with: replacement)
      expect(try self.estimate(length: 2_048, metadata: changed)).to(throwError())
    }
    let options = ChatLoadOptions(draftModel: "/math", speculation: .dflash)
    expect(
      try ChatMemoryEstimate.estimate(
        metadata: self.target, modelBytes: 1, contextLength: 1, options: options)
    ).to(throwError())
    expect(
      try ChatMemoryEstimate.estimate(
        metadata: ChatMemoryFixtures.hybrid,
        modelBytes: 1,
        contextLength: 512,
        options: options,
        draftBytes: 1,
        draftMetadata: Data(self.draft.utf8))
    ).to(throwError())
  }
}
