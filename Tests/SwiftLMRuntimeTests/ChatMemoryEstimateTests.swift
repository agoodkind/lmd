//
//  ChatMemoryEstimateTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class ChatMemoryEstimateTests: XCTestCase {
  private let dense = ChatMemoryFixtures.dense
  private let hybrid = ChatMemoryFixtures.hybrid
  private let draft = ChatMemoryFixtures.draft

  func testMetalRoundsEachDecodedBufferBeforeSumming() throws {
    let sizes: [Int64] = [4_096, 16_385, 32_768, 32_769, 1_048_577]
    let padding = try ChatMemoryEstimate.allocatorPadding(sizes, pageSize: 16_384)
    expect(padding) == 16_383 + 32_767 + 262_143
    expect(try ChatMemoryEstimate.allocatorPadding([Int64.max], pageSize: 16_384))
      .to(throwError())
  }

  func testGGUFUsesDecodedWeightsAndExplicitHeadSizeForEachSlot() throws {
    let file = try ggufFile()
    let estimate = try ChatMemoryEstimate.estimate(
      ggufAt: file,
      contextLength: 17,
      options: ChatLoadOptions(prefillSize: 4, parallel: 2)
    )
    // MLX repacks 292 Q4_0 groups to 20 bytes each. Five FP32 norms add 640 bytes.
    expect(estimate.modelBytes) == 6_480
    expect(estimate.contextLength) == 17
    // FP32 attention norms promote the query, key and value projections.
    expect(estimate.kvBits) == 32
    expect(estimate.cacheBytes) == 8_704
    // Each slot converts 288 scale and bias pairs in the block and four at the output.
    expect(estimate.layerCastBytes) == 2_304
    expect(estimate.outputCastBytes) == 32
    expect(estimate.prefillBytes) == 9_728
    expect(estimate.decodeBytes) == 5_888
    expect(estimate.totalBytes) == 24_912
    expect(estimate.isLowerBound) == true
  }

  func testGGUFTiedOutputCastsHalfWeightsDuringVocabularyProjection() throws {
    let file = try ggufFile(halfEmbedding: true)
    let estimate = try ChatMemoryEstimate.estimate(ggufAt: file, contextLength: 1)
    // The projection needs a 4 x 32 FP32 copy, four logits and one 32-element input.
    expect(estimate.outputCastBytes) == 512
    expect(estimate.layerCastBytes) == 2_304
    expect(estimate.prefillBytes) == 2_960
    expect(estimate.decodeBytes) == 2_960
    expect(estimate.totalBytes) == estimate.modelBytes + estimate.cacheBytes + 2_960
  }

  func testGGUFCastsDenseQueryAndAffineProjectionsOncePerSlot() throws {
    let file = try ggufFile(halfQuery: true)
    let estimate = try ChatMemoryEstimate.estimate(ggufAt: file, contextLength: 1)
    // The 64 x 32 query needs 8,192 bytes. The other matrices use 224 affine groups.
    expect(estimate.layerCastBytes) == 9_984
    expect(estimate.outputCastBytes) == 32
    expect(estimate.decodeBytes) == 10_624
  }

  func testGGUFImageUsesMergedPatchesAndPaddedAttentionHeads() throws {
    let vision = Data(
      """
      {
        "patch_size":2, "spatial_merge_size":2, "temporal_patch_size":2, "in_channels":3,
        "hidden_size":72, "intermediate_size":144, "num_heads":1, "out_hidden_size":32
      }
      """.utf8)
    let processor = Data(#"{"max_pixels":64}"#.utf8)
    func workspace(_ length: Int?, text: Int64 = 0) throws -> Int64? {
      let image = try ChatMemoryEstimate.imageWorkspace(
        vision: vision, processor: processor, contextLength: length)
      return try image?.prefillBytes(text: text)
    }
    // Four merged tokens use 16 patches. Each patch needs 96 input bytes,
    // four 72-wide half rows and four 80-wide half rows for fused attention.
    expect(try workspace(8)) == 20_992
    expect(try workspace(2)) == 10_496
    expect(try workspace(8, text: 30_000)) == 31_792
    expect(try workspace(nil)) == nil
    expect(
      try ChatMemoryEstimate.imageWorkspace(vision: vision, processor: nil, contextLength: 8)
    ).to(throwError())
  }

  func testGGUFDoesNotReserveTrainingWindowForUnboundedHistory() throws {
    let file = try ggufFile()
    expect {
      try ChatMemoryEstimate.estimate(
        ggufAt: file, contextLength: 17, options: ChatLoadOptions(speculation: .mtp))
    }.to(
      throwError(
        ChatMemoryEstimate.EstimationError.invalid(
          "MTP requires a GGUF checkpoint with a prediction head.")))
    let estimate = try ChatMemoryEstimate.estimate(ggufAt: file, contextLength: nil)
    expect(estimate.contextLength) == nil
    expect(estimate.totalBytes) == 6_480
    expect(estimate.isLowerBound) == true
    expect {
      try ChatMemoryEstimate.estimate(
        ggufAt: file, contextLength: 17, options: ChatLoadOptions(speculation: .dflash2))
    }.to(
      throwError(
        ChatMemoryEstimate.EstimationError.unsupported(
          "Select a compatible Qwen4 or Qwen3.5 family target.")))
  }

  private func ggufFile(halfEmbedding: Bool = false, halfQuery: Bool = false) throws -> URL {
    let url = FileManager.default.temporaryDirectory
      .appendingPathComponent(UUID().uuidString)
      .appendingPathExtension("gguf")
    var fixture = GGUF()
    let data = fixture.make(halfEmbedding: halfEmbedding, halfQuery: halfQuery)
    try data.write(to: url, options: .withoutOverwriting)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    return url
  }

  func testDenseWindowSharesWeightsAndCountsEachSlotAtNativePrecision() throws {
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: dense,
      modelBytes: 1_000,
      contextLength: 17,
      options: ChatLoadOptions(prefillSize: 4, parallel: 2),
      kvBits: 4)
    expect(estimate.kvBits) == 16
    expect(estimate.cacheBytes) == 8_704
    expect(estimate.prefillBytes) == 3_072
    expect(estimate.decodeBytes) == 768
    expect(estimate.totalBytes) == 12_776
    expect(estimate.isLowerBound) == false
    let data = try JSONEncoder().encode(estimate)
    expect(try JSONDecoder().decode(ChatMemoryEstimate.self, from: data)) == estimate
  }

  func testHybridCountsFixedHistoryAndBothCachesInEachGrowthStep() throws {
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: hybrid, modelBytes: 0, contextLength: 257, options: ChatLoadOptions(prefillSize: 4))
    expect(estimate.cacheBytes) == 33_608
    expect(estimate.prefillBytes) == 4_736 + 840
    expect(estimate.decodeBytes) == 1_184
  }

  func testMissingCapacityReturnsOnlyKnownWeightsAndRecurrentState() throws {
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: hybrid, modelBytes: 1_000, contextLength: nil, draftBytes: 500)
    expect(estimate.isLowerBound) == true
    expect(estimate.contextLength) == nil
    expect(estimate.cacheBytes) == 840
    expect(estimate.totalBytes) == 2_340
  }

  private func qwen35(_ type: String, fields: String) -> Data {
    Data(
      """
      {
        "model_type":"\(type)", "hidden_size":16, "vocab_size":32, "intermediate_size":32,
        "num_hidden_layers":4, "num_attention_heads":2, "num_key_value_heads":1, "head_dim":8,
        "linear_num_value_heads":2, "linear_num_key_heads":1, "linear_conv_kernel_dim":3,
        "linear_value_head_dim":8, "linear_key_head_dim":8, \(fields)
      }
      """.utf8)
  }

  func testQwen35GGUFScheduleOverridesIntervalAndBoundsOnlyFullAttention() throws {
    let metadata = qwen35(
      "qwen3_5",
      fields: """
        "full_attention_interval":4,
        "layer_types":["full_attention","linear_attention","linear_attention","full_attention"]
        """)
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: metadata,
      modelBytes: 1_000,
      contextLength: 17,
      options: ChatLoadOptions(prefillSize: 4, parallel: 2))
    // Each recurrent layer needs 128 convolution bytes and 512 FP32 state bytes.
    // Each full-attention layer uses 17 rows of 32 bytes per slot.
    expect(estimate.cacheBytes) == 4_736
    expect(estimate.prefillBytes) == 1_088 + 2 * 1_280 + 2 * estimate.cacheBytes
    expect(estimate.decodeBytes) == 272 + 2 * estimate.cacheBytes
    // One prompt retains 16 attention rows and five recurrent checkpoints.
    expect(estimate.promptSnapshotBytes) == 2_304
    expect(estimate.historySnapshotBytes) == 5_120
    expect(estimate.totalBytes) == 14_248 + 2 * 1_280 + 2 * estimate.cacheBytes
    expect(estimate.isLowerBound) == true
  }

  func testQwen35MoEUsesActiveExpertsAndRoundsOnlyUnboundedAttention() throws {
    let metadata = qwen35(
      "qwen3_5_moe",
      fields: """
        "dtype":"bfloat16", "num_experts":16, "num_experts_per_tok":4, "moe_intermediate_size":32,
        "shared_expert_intermediate_size":32,
        "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]
        """)
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: metadata,
      modelBytes: 1,
      contextLength: nil,
      options: ChatLoadOptions(prefillSize: 4),
      activeTokens: 257)
    expect(estimate.cacheBytes) == 18_304
    expect(estimate.prefillBytes) == 1_152 + 1_920
    expect(estimate.decodeBytes) == 288
    expect(estimate.isLowerBound) == false
    let minimum = try ChatMemoryEstimate.estimate(
      metadata: metadata, modelBytes: 1, contextLength: nil)
    expect(minimum.totalBytes) == 1_921
    expect(minimum.isLowerBound) == true
  }

  func testQwen35NestedTextMetadataUsesExplicitOrDefaultInterval() throws {
    for (fields, bytes) in [
      (#""full_attention_interval":2"#, 2_368), (#""dtype":"float16""#, 2_464),
    ] {
      let config = qwen35("qwen3_5_text", fields: fields)
      let text = try XCTUnwrap(String(data: config, encoding: .utf8))
      let root = Data(#"{"model_type":"qwen3_5","text_config":\#(text)}"#.utf8)
      let estimate = try ChatMemoryEstimate.estimate(
        metadata: root, modelBytes: 0, contextLength: 17)
      expect(estimate.cacheBytes) == Int64(bytes)
    }
  }

  func testQwen35RequiresRealDimensionsAndDFlash2Weights() {
    let incomplete = Data(#"{"model_type":"qwen3_5","num_hidden_layers":12}"#.utf8)
    expect {
      try ChatMemoryEstimate.estimate(metadata: incomplete, modelBytes: 1, contextLength: 1)
    }.to(
      throwError(
        ChatMemoryEstimate.EstimationError.unsupported("Incomplete Qwen3.5 text dimensions.")))
    for fields in [#""full_attention_interval":0"#, #""layer_types":["indexed_attention"]"#] {
      expect {
        try ChatMemoryEstimate.estimate(
          metadata: self.qwen35("qwen3_5", fields: fields), modelBytes: 1, contextLength: 1)
      }.to(throwError())
    }
    let missing = ChatMemoryEstimate.EstimationError.invalid(
      "Provide the DFlash draft metadata and weight size.")
    expect {
      try ChatMemoryEstimate.estimate(
        metadata: self.qwen35("qwen3_5", fields: #""full_attention_interval":4"#),
        modelBytes: 1,
        contextLength: 1,
        options: ChatLoadOptions(speculation: .dflash2),
        draftMetadata: self.draft
      )
    }.to(throwError(missing))
  }

}

// MARK: - DFlash2

extension ChatMemoryEstimateTests {
  func testDFlashWindowCaptureAndRollback() throws {
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: hybrid,
      modelBytes: 1_000,
      contextLength: 9,
      options: ChatLoadOptions(speculation: .dflash2),
      draftBytes: 500,
      draftMetadata: draft)
    expect(estimate.draftCacheBytes) == 256
    // Text prefill needs 1,728 bytes and an 840-byte checkpoint without the draft cache.
    expect(estimate.prefillBytes) == 2_312
    expect(estimate.decodeBytes) == 1_864
    expect(estimate.isLowerBound) == false
  }

  func testPreemptionUsesTheCheckpointWindowForReservationAndLaunch() throws {
    let options = ChatLoadOptions(preemption: true)
    let metadata = Data(
      """
      {"model_type":"llama","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,
       "vocab_size":128,"intermediate_size":128,"max_position_embeddings":512}
      """.utf8)
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: metadata, modelBytes: 1_000, contextLength: nil, options: options)
    let config = ModelLoadConfig(chat: options, memoryEstimate: estimate)
    expect(config.chatContextLength) == 512
    expect(ModelLoadConfig(memoryEstimate: estimate).chatContextLength) == nil
    expect(
      try ChatMemoryEstimate.estimate(
        metadata: self.dense, modelBytes: 1_000, contextLength: nil, options: options)
    ).to(throwError())
  }

  func testPreemptibleHybridPrefillReservesCheckpointsPerRequest() throws {
    let metadata = qwen35("qwen3_5", fields: #""full_attention_interval":4"#)
    func estimate(_ enabled: Bool) throws -> ChatMemoryEstimate {
      let options = ChatLoadOptions(promptCacheEntries: 3, parallel: 2, preemption: enabled)
      return try ChatMemoryEstimate.estimate(
        metadata: metadata, modelBytes: 1_000, contextLength: 32_768, options: options)
    }
    let ordinary = try estimate(false)
    let preemptible = try estimate(true)
    // Each of three recurrent layers stores two convolution rows and two FP32 matrices.
    let checkpoints: Int64 = 4 * 3 * (128 + 512)
    // Two slots can prepare prompts while two more requests wait with their own state.
    expect(preemptible.prefillBytes - ordinary.prefillBytes) == 2 * checkpoints
    expect(preemptible.decodeBytes - ordinary.decodeBytes) == 2 * checkpoints
    expect(preemptible.cacheBytes) == 2 * ordinary.cacheBytes
    expect(preemptible.historySnapshotBytes) == ordinary.historySnapshotBytes
    expect(preemptible.totalBytes - ordinary.totalBytes) == ordinary.cacheBytes + 2 * checkpoints
  }

  func testPreemptionReservesBothSuspendedTargetsAndDraftsWithoutMoreRunningSlots() throws {
    func estimate(_ preemption: Bool) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: hybrid,
        modelBytes: 1_000,
        contextLength: 9,
        options: ChatLoadOptions(speculation: .dflash2, parallel: 2, preemption: preemption),
        draftBytes: 500,
        draftMetadata: draft)
    }
    let active = try estimate(false)
    let enabled = try estimate(true)
    expect(enabled.parallel) == active.parallel
    expect(enabled.cacheBytes) == active.cacheBytes * 2
    expect(enabled.draftCacheBytes) == active.draftCacheBytes * 2
    // The draft retains one 16-element BF16 target feature for each of nine tokens.
    let retained = active.cacheBytes + active.draftCacheBytes + 2 * 288
    expect(enabled.totalBytes - active.totalBytes) == retained
  }

  func testDFlashRetainedStateUsesEntryCountAndUnpaddedPromptLength() throws {
    func estimate(_ slots: Int, _ entries: Int, _ tokens: Int?) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: hybrid,
        modelBytes: 1_000,
        contextLength: tokens,
        options: ChatLoadOptions(
          speculation: .dflash2, promptCacheEntries: entries, parallel: slots),
        draftBytes: 500,
        draftMetadata: draft)
    }
    let single = try estimate(1, 1, 9)
    let shared = try estimate(2, 1, 9)
    let three = try estimate(2, 3, 9)
    // The recurrent state uses 840 bytes. Each saved token adds 64 bytes for attention
    // and the indexer plus 32 bytes for the draft input.
    expect(single.promptSnapshotBytes) == 1_608
    expect(shared.promptSnapshotBytes) == single.promptSnapshotBytes
    expect(three.promptSnapshotBytes) == 4_824
    expect(shared.historySnapshotBytes) == 3_360
    expect(three.historySnapshotBytes) == 10_080
    expect(three.totalBytes - shared.totalBytes) == 9_936
    // At 32 tokens the first complete reply page adds one recurrent state and one row.
    expect(try estimate(1, 1, 32).historySnapshotBytes) == 4_296
    expect(try estimate(1, 1, 33).historySnapshotBytes) == 4_200
    expect(try estimate(1, 1, 63).historySnapshotBytes) == 3_360
    expect(try estimate(1, 1, nil).historySnapshotBytes) == nil
    expect(try estimate(2, 1, 1).promptSnapshotBytes) == 0
    expect(try estimate(1, 1, nil).promptSnapshotBytes) == nil
    expect(try estimate(1, .max, 9)).to(throwError())
  }

  func testDFlashPrefillIncludesLiveCapturesAndPackedDraftFeatures() throws {
    func estimate(_ slots: Int, _ step: Int) throws -> Int64 {
      try ChatMemoryEstimate.estimate(
        metadata: hybrid,
        modelBytes: 1_000,
        contextLength: 9,
        options: ChatLoadOptions(speculation: .dflash2, prefillSize: step, parallel: slots),
        draftBytes: 500,
        draftMetadata: draft
      ).prefillBytes
    }
    // Nine tokens retain 288 bytes of captures per request. Draft projection needs 576 bytes.
    expect(try estimate(1, 1)) == 864
    expect(try estimate(2, 1)) == 2_304
    expect(try estimate(2, 9)) == 4_624
  }

  func testUnsupportedFamilyTakesPrecedenceOverUnrelatedTextMetadata() {
    let unknown = Data(#"{"model_type":"other","text_config":{"hidden_size":[]}}"#.utf8)
    expect {
      try ChatMemoryEstimate.estimate(metadata: unknown, modelBytes: 1, contextLength: 1)
    }.to(throwError(ChatMemoryEstimate.EstimationError.unsupported("other")))
  }

  func testRejectsIncompatibleDraftAndZeroHeadsAndByteOverflow() {
    let invalid = Data(
      """
      {
        "model_type":"qwen3", "hidden_size":32, "vocab_size":128, "num_hidden_layers":1,
        "num_attention_heads":0, "num_key_value_heads":0
      }
      """.utf8)
    expect {
      try ChatMemoryEstimate.estimate(metadata: invalid, modelBytes: 1, contextLength: 1)
    }.to(throwError())
    expect {
      try ChatMemoryEstimate.estimate(metadata: self.hybrid, modelBytes: .max, contextLength: 1)
    }.to(throwError())
    expect {
      try ChatMemoryEstimate.estimate(
        metadata: self.hybrid,
        modelBytes: 1,
        contextLength: 1,
        options: ChatLoadOptions(speculation: .dflash2),
        draftMetadata: self.dense)
    }.to(throwError())
  }

}

// MARK: - ChatMemoryEstimateTests

extension ChatMemoryEstimateTests {
  // Qwen3 can use a 32-wide head even when hidden_size / attention_heads is 16.
  private struct GGUF {
    private var header = Data("GGUF".utf8)
    private var weights = Data()

    mutating func make(halfEmbedding: Bool, halfQuery: Bool) -> Data {
      let parameters: [String: UInt32] = [
        "qwen3.embedding_length": 32, "qwen3.feed_forward_length": 32,
        "qwen3.attention.head_count": 2, "qwen3.attention.head_count_kv": 1,
        "qwen3.block_count": 1, "qwen3.context_length": 128, "tokenizer.ggml.eos_token_id": 3,
      ]
      let strings = [
        "general.architecture": "qwen3", "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2", "tokenizer.chat_template": "test",
      ]
      let floats: [String: Float] = [
        "qwen3.attention.layer_norm_rms_epsilon": 0.00001, "qwen3.rope.freq_base": 10_000,
      ]
      put(UInt32(3))
      put(UInt64(13))
      put(UInt64(parameters.count + strings.count + floats.count + 3))
      for (key, value) in parameters {
        string(key)
        put(UInt32(4))
        put(value)
      }
      for (key, value) in strings {
        string(key)
        put(UInt32(8))
        string(value)
      }
      for (key, value) in floats {
        string(key)
        put(UInt32(6))
        put(value.bitPattern)
      }
      tokenizer()
      tensor("token_embd", rows: 4, half: halfEmbedding)
      tensor("output_norm")
      for key in ["attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"] {
        tensor("blk.0.\(key)")
      }
      tensor("blk.0.attn_q", rows: 64, half: halfQuery)
      tensor("blk.0.attn_output", rows: 32, width: 64)
      for key in ["attn_k", "attn_v", "ffn_gate", "ffn_up", "ffn_down"] {
        tensor("blk.0.\(key)", rows: 32)
      }
      while !header.count.isMultiple(of: 32) { header.append(0) }
      return header + weights
    }

    private mutating func tokenizer() {
      for (key, values) in ["tokens": ["a", "b", "ab", "</s>"], "merges": ["a b"]] {
        string("tokenizer.ggml.\(key)")
        put(UInt32(9))
        put(UInt32(8))
        put(UInt64(values.count))
        for value in values { string(value) }
      }
      string("tokenizer.ggml.token_type")
      put(UInt32(9))
      put(UInt32(5))
      put(UInt64(4))
      for value in [1, 1, 1, 3] { put(Int32(value)) }
    }

    private mutating func tensor(
      _ name: String, rows: Int = 0, width: Int = 32, half: Bool = false
    ) {
      string("\(name).weight")
      put(UInt32(rows == 0 ? 1 : 2))
      put(UInt64(width))
      if rows > 0 { put(UInt64(rows)) }
      put(UInt32(half ? 1 : (rows == 0 ? 0 : 2)))
      while !weights.count.isMultiple(of: 32) { weights.append(0) }
      put(UInt64(weights.count))
      let rowBytes = half ? width * 2 : (width / 32) * 18
      let bytes = rows == 0 ? width * 4 : rows * rowBytes
      weights.append(Data(repeating: 0, count: bytes))
    }

    private mutating func put<T: FixedWidthInteger>(_ value: T) {
      withUnsafeBytes(of: value.littleEndian) { header.append(contentsOf: $0) }
    }

    private mutating func string(_ value: String) {
      put(UInt64(value.utf8.count))
      header.append(contentsOf: value.utf8)
    }
  }
}
