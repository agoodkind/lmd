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
import XCTest

@testable import SwiftLMRuntime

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

  private let smallTarget = """
    {"model_type":"qwen3_8_text","dtype":"bfloat16","hidden_size":16,"vocab_size":1024,
     "num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
     "max_position_embeddings":512,"intermediate_size":32,"full_attention_interval":4,
     "linear_num_value_heads":1,"linear_num_key_heads":1,"linear_conv_kernel_dim":2,
     "linear_value_head_dim":4,"linear_key_head_dim":4}
    """

  private let sliding = """
    {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16",
     "hidden_size":16,"vocab_size":1024,"num_target_layers":4,"is_causal":false,
     "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
     "max_position_embeddings":512,"intermediate_size":32,"rms_norm_eps":1e-6,
     "rope_parameters":{"rope_type":"default","rope_theta":10000000},
     "layer_types":["sliding_attention","sliding_attention"],"use_sliding_window":true,
     "sliding_window":8,"dflash_config":{"mask_token_id":1000,"target_layer_ids":[1,3],
     "block_size":4,"conv_group_size":4,"conv_kernel_size":2,"selector_rank":4,"selector_top_k":2}}
    """

  private func slidingEstimate(
    length: Int? = 16,
    target: String? = nil,
    draft: String? = nil,
    options: ChatLoadOptions = .init(draftModel: "/draft", speculation: .dflash2)
  ) throws -> ChatMemoryEstimate {
    try ChatMemoryEstimate.estimate(
      metadata: Data((target ?? smallTarget).utf8),
      modelBytes: 8_192,
      contextLength: length,
      options: options,
      draftBytes: 4_096,
      draftMetadata: Data((draft ?? sliding).utf8))
  }

}

// MARK: - DFlashMemoryTests

extension DFlashMemoryTests {
  func testDFlash2SlidingWindowKeepsTargetReplayAndSuspendedInputs() throws {
    let active = try slidingEstimate()
    let options = ChatLoadOptions(
      draftModel: "/draft", speculation: .dflash2, preemption: true)
    let paused = try slidingEstimate(options: options)
    // Two draft layers each retain eight BF16 key and value pairs of width eight.
    expect(active.draftCacheBytes) == 512
    let short = try slidingEstimate(length: 4)
    expect(short.draftCacheBytes) == 256
    expect(paused.draftCacheBytes) == 3 * active.draftCacheBytes
    expect(paused.cacheBytes) == 3 * active.cacheBytes
    // Each proposal keeps every FP32 score and UInt32 index until the top-two gather.
    let scoresAndIndices: Int64 = 3 * 1_024 * (4 + 4)
    let queriesAndCandidates: Int64 = 3 * (4 + 2 * (4 + 2)) * 4
    expect(active.decodeBytes) == scoresAndIndices + queriesAndCandidates
    let retained: Int64 = 16 * 2 * 16 * 2 + 16 * 8 + 1_024 + (16 + 3 + 4) * 4
    let suspended = active.cacheBytes + active.draftCacheBytes + retained
    expect(paused.totalBytes - active.totalBytes) == 2 * suspended
    let full = try slidingEstimate(length: nil)
    expect(full.contextLength) == 512
    expect(full.draftCacheBytes) == active.draftCacheBytes
    // Three recurrent layers use 88 bytes each. Verification can append inside a page.
    expect(full.cacheBytes) == 3 * 88 + (512 + 255) * 32
    expect(full.prefillBytes) > active.prefillBytes
    let launch = ModelLoadConfig(
      chat: .init(draftModel: "/draft", speculation: .dflash2), memoryEstimate: full)
    expect(launch.chatContextLength) == 512
    let flat = sliding.replacingOccurrences(
      of: #""is_causal":false"#, with: #""is_causal":false,"block_size":4"#)
    let repeated = try slidingEstimate(draft: flat)
    expect(repeated) == active
  }

  func testDFlash2VisionReservesTheLargerOfEncoderAndMergedTargetWork() throws {
    let model = ModelDescriptor(
      id: "vision",
      displayName: "Vision",
      path: "/vision",
      capabilities: ModelCapabilities(vision: true))
    var options = ChatLoadOptions(
      draftModel: "/draft", speculation: .dflash2, stateFormat: .fp32, promptCacheEntries: 1)
    options.resolveDFlashVision(for: model) { _ in true }
    expect(try self.slidingEstimate(options: options)).to(throwError())
    let metadata = """
      {"model_type":"qwen3_8","text_config":\(smallTarget),
       "vision_config":{"patch_size":2,"spatial_merge_size":2,"temporal_patch_size":2,
       "hidden_size":64,"num_heads":1,"intermediate_size":128,"out_hidden_size":16}}
      """
    let media = try slidingEstimate(target: metadata, options: options)
    let text = try slidingEstimate()
    let patches: Int64 = 16 * 4
    let pixels = patches * 2 * 2 * 3 * 2 * 4
    let encoder = patches * 64 * 2 * 5
    let delta: Int64 = 4
    expect(media.prefillBytes) == pixels + delta + encoder
    expect(media.decodeBytes) == pixels + delta + text.decodeBytes
    expect(media.cacheBytes) == text.cacheBytes
    expect(media.draftCacheBytes) == text.draftCacheBytes
    expect(media.promptSnapshotBytes) == text.promptSnapshotBytes
    let small = metadata.replacingOccurrences(
      of: #""spatial_merge_size":2"#, with: #""spatial_merge_size":1"#)
    let merged = try slidingEstimate(target: small, options: options)
    let embeddings: Int64 = 16 * 16 * 2
    let positions: Int64 = 16 * 3 * 4
    expect(merged.prefillBytes) == pixels / 4 + delta + embeddings + positions + text.prefillBytes
  }

  func testGGUFDFlashReservesTheChunkJoinBeforeProjectingTheDraft() throws {
    let model = ModelDescriptor(
      id: "vision",
      displayName: "Vision",
      path: "/vision.gguf",
      capabilities: ModelCapabilities(vision: true))
    var options = ChatLoadOptions(draftModel: "/math", speculation: .dflash, prefillSize: 1)
    options.resolveDFlashVision(for: model) { _ in true }
    let tokens: Int64 = 2_048
    let pixels = tokens * 2 * 2 * 3 * 2 * 4
    let merged = tokens * 1_024 * 2
    let image = ChatMemoryEstimate.ImageWorkspace(
      input: pixels, vision: merged + tokens * 64 * 2, merged: merged)
    let workspace = ChatMemoryEstimate.GGUFWorkspace(
      float32Attention: false, float32Output: false, outputCasts: 0, layerCasts: 0, image: image
    ) { _ in 0 }
    let result = try ChatMemoryEstimate.estimate(
      metadata: target,
      modelBytes: 625_229_487,
      contextLength: Int(tokens),
      gguf: workspace,
      options: options,
      draftBytes: 173_050_824,
      draftMetadata: Data(draft.utf8))
    let positions = tokens * 3 * 4
    let capture = tokens * 5 * 1_024 * 2
    // The join reads the per-chunk features while writing one contiguous tensor.
    expect(result.prefillBytes) == pixels + 4 + positions + merged + 2 * capture
    let text = try estimate(length: Int(tokens), step: 1)
    expect(result.decodeBytes) == pixels + 4 + text.decodeBytes
    expect(result.draftCacheBytes) == text.draftCacheBytes
  }

  func testQwen38PublishedDraftWindowAndMask() throws {
    let publishedTarget = """
      {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","dtype":"bfloat16",
       "hidden_size":5120,"vocab_size":248320,"num_hidden_layers":64,"num_attention_heads":24,
       "num_key_value_heads":4,"head_dim":256,"max_position_embeddings":262144,
       "intermediate_size":17408,"full_attention_interval":4,"linear_num_value_heads":48,
       "linear_num_key_heads":16,"linear_conv_kernel_dim":4,"linear_value_head_dim":128,
       "linear_key_head_dim":128}}
      """
    let publishedDraft = """
      {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16",
       "hidden_size":5120,"vocab_size":248320,"num_target_layers":64,"is_causal":false,
       "attention_bias":false,"tie_word_embeddings":false,"hidden_act":"silu",
       "num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
       "max_position_embeddings":262144,"intermediate_size":17408,"rms_norm_eps":1e-6,
       "rope_parameters":{"rope_type":"default","rope_theta":10000000},
       "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                      "sliding_attention","sliding_attention"],
       "use_sliding_window":true,"sliding_window":2048,"dflash_config":{"mask_token_id":248070,
       "target_layer_ids":[5,19,33,47,61],"block_size":8,"conv_group_size":16,
       "conv_kernel_size":2,"selector_rank":256,"selector_top_k":16}}
      """
    let result = try slidingEstimate(length: 4_096, target: publishedTarget, draft: publishedDraft)
    let bytesPerToken: Int64 = 5 * 2 * 8 * 128 * 2
    expect(result.draftCacheBytes) == 2_048 * bytesPerToken
    expect(result.isLowerBound) == false
    let invalid = publishedDraft.replacingOccurrences(of: "248070", with: "248077")
    expect(try self.slidingEstimate(target: publishedTarget, draft: invalid)).to(throwError())
  }

  func testMoEDFlash2SelectsOnlyMatchingDraftsAndReservesSerialState() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("config.json")
    try Data([1]).write(to: directory.appendingPathComponent("model.safetensors"))
    for ornith in [false, true] {
      let (target, draft) = Self.moePair(ornith: ornith)
      let width = ornith ? 3_072 : 2_048
      try Data(target.utf8).write(to: file)
      func descriptor(_ id: String) -> ModelDescriptor {
        ModelDescriptor(id: id, displayName: id, path: directory.path, sizeBytes: 1)
      }
      let id = ornith ? "Qwen/Qwen3.5-122B-A10B" : "mlx-community/Qwen3.6-35B-A3B-4bit"
      let expected = ornith ? "incoai/Ornith-1.5-122B-DFlash2" : "incoai/Qwen3.6-35B-A3B-DFlash2"
      expect(try ChatMemoryEstimate.defaultDFlash2Draft(for: descriptor(id))) == expected
      expect(try ChatMemoryEstimate.supportsDFlashVision(descriptor(id))) == true
      if ornith {
        expect(try ChatMemoryEstimate.defaultDFlash2Draft(for: descriptor("custom"))) == expected
      } else {
        for ambiguous in ["custom", "Qwen3.5-35B-A3B", "Qwen3.6-35B-A3Bigger"] {
          expect(try ChatMemoryEstimate.defaultDFlash2Draft(for: descriptor(ambiguous))).to(
            throwError())
        }
      }

      let active = try slidingEstimate(length: 4_096, target: target, draft: draft)
      let paused = try slidingEstimate(
        length: 4_096,
        target: target,
        draft: draft,
        options: .init(draftModel: "/override", speculation: .dflash2, preemption: true))
      expect(active.draftCacheBytes) == 2_048 * 6 * 2 * 8 * 128 * 2
      expect(paused.draftCacheBytes) == 3 * active.draftCacheBytes
      expect(paused.cacheBytes) == 3 * active.cacheBytes
      expect(paused.prefillBytes - active.prefillBytes) >= Int64(2 * 4_096 * 8 * width * 2)
      for (field, replacement) in [
        ("248077", "248076"), ("[1,", "[0,"), ("10000000", "1000000"),
        (#""selector_rank":256"#, #""selector_rank":128"#),
      ] {
        let invalid = draft.replacingOccurrences(of: field, with: replacement)
        expect(try self.slidingEstimate(target: target, draft: invalid)).to(throwError())
      }
      let (flat, _) = Self.moePair(ornith: ornith, nested: false)
      for layout in [flat, target] {
        let gguf = layout.replacingOccurrences(of: "qwen3_5_moe_text", with: "qwen3_5_moe")
        expect(try self.slidingEstimate(target: gguf, draft: draft)).toNot(throwError())
      }
      for wrong in Self.invalidMoETargets(target, flat: flat) {
        try Data(wrong.utf8).write(to: file)
        expect(try ChatMemoryEstimate.defaultDFlash2Draft(for: descriptor(id))).to(throwError())
        expect(try self.slidingEstimate(target: wrong, draft: draft)).to(throwError())
      }
      expect(
        try self.slidingEstimate(
          target: target,
          draft: draft,
          options: .init(draftModel: "/override", speculation: .dflash2, kvFormat: .int8))
      ).to(throwError())
    }
  }

  func testDFlash2RejectsIncompatibleSerialDraftSettings() throws {
    for (key, value) in [
      ("DFlash2DraftModel", "DFlashDraftModel"),
      (#""is_causal":false"#, #""is_causal":true"#),
      (#""is_causal":false"#, #""is_causal":false,"block_size":8"#),
      (#""is_causal":false"#, #""is_causal":false,"attention_bias":true"#),
      (#""is_causal":false"#, #""is_causal":false,"selector_top_k":4"#),
      (#""is_causal":false"#, #""is_causal":false,"quantization":{"bits":4}"#),
      (#""hidden_size":16"#, #""hidden_size":32"#),
      (#""vocab_size":1024"#, #""vocab_size":1025"#),
      (#""num_target_layers":4"#, #""num_target_layers":3"#),
      ("[1,3]", "[3,3]"), ("[1,3]", "[1,4]"), (#""mask_token_id":1000"#, #""mask_token_id":1024"#),
      ("sliding_attention", "full_attention"), ("true", "false"),
      (#""sliding_window":8"#, #""sliding_window":0"#),
      (#""block_size":4,"#, ""), (#""block_size":4"#, #""block_size":1"#),
      (#""conv_group_size":4"#, #""conv_group_size":3"#),
      (#""conv_kernel_size":2"#, #""conv_kernel_size":3"#),
      (#""selector_rank":4"#, #""selector_rank":0"#),
      (#""selector_top_k":2"#, #""selector_top_k":1025"#),
      (#""selector_top_k":2"#, #""selector_top_k":2,"output_multiplier":2"#),
      ("512", "15"),
    ] {
      let changed = sliding.replacingOccurrences(of: key, with: value)
      expect(try self.slidingEstimate(draft: changed)).to(throwError(), description: key)
    }
    let short = smallTarget.replacingOccurrences(of: "512", with: "15")
    expect(try self.slidingEstimate(target: short)).to(throwError())
  }

  func testSerialDFlash2RejectsCacheOverridesBeforeSelectingPrecision() throws {
    let expected = ChatMemoryEstimate.EstimationError.invalid(
      "Use serial DFlash2 with native caches and without prompt snapshots.")
    for options in [
      ChatLoadOptions(speculation: .dflash2, stateFormat: .bf16),
      .init(speculation: .dflash2, kvFormat: .int8),
      .init(speculation: .dflash2, kvFormat: .bf16),
      .init(speculation: .dflash2, turboKV: true),
      .init(speculation: .dflash2, turboKVBits: .three),
      .init(speculation: .dflash2, activeKVDiskMB: 1),
      .init(speculation: .dflash2, promptCacheEntries: 2),
      .init(speculation: .dflash2, promptCacheDiskMB: 1),
    ] {
      expect(try self.slidingEstimate(options: options)).to(throwError(expected))
    }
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
