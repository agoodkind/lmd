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

  func testConvertedSmolLMWeightsAndColdPromptPeaks() throws {
    func estimate(
      _ mode: String, bits: Int, group: Int, bytes: Int64, extra: String = ""
    ) throws -> ChatMemoryEstimate {
      let source = try XCTUnwrap(String(data: draft, encoding: .utf8))
      let settings = """
        "mode":"\(mode)","bits":\(bits),"group_size":\(group),"model.norm":false,
        "model.layers.0.input_layernorm":false,"model.layers.0.post_attention_layernorm":false,
        "model.layers.0.self_attn.rope":false\(extra)
        """
      let json = source.replacingOccurrences(of: #""bits":4,"group_size":64"#, with: settings)
      return try ChatMemoryEstimate.estimate(
        metadata: Data(json.utf8),
        modelBytes: bytes,
        contextLength: 512,
        options: .init(prefillSize: 128))
    }
    func check(_ result: ChatMemoryEstimate, resident: Int64, peak: Int64) {
      expect(result.allocatorPaddingBytes) == resident - result.modelBytes
      expect(result.totalBytes) >= peak
    }
    try check(
      estimate("affine", bits: 4, group: 64, bytes: 79_223_311),
      resident: 81_158_784,
      peak: 178_938_824)
    try check(
      estimate("affine", bits: 8, group: 64, bytes: 146_463_954),
      resident: 152_855_168,
      peak: 277_472_240)
    try check(
      estimate("mxfp4", bits: 4, group: 32, bytes: 74_983_469),
      resident: 76_462_720,
      peak: 228_375_552)
    try check(
      estimate("mxfp8", bits: 8, group: 32, bytes: 142_223_910),
      resident: 148_159_104,
      peak: 285_293_552)
    try check(
      estimate("nvfp4", bits: 4, group: 16, bytes: 79_185_929),
      resident: 81_880_704,
      peak: 183_134_152)
    let mixed = try estimate(
      "mxfp4", bits: 4, group: 32, bytes: 74_983_469, extra: #","model.layers.0.mlp.up_proj":false"#
    )
    expect(mixed.allocatorPaddingBytes) == nil
  }

  func testProjectionBiasStorageIsIndependentOfQuantizationBiases() throws {
    let source = try XCTUnwrap(String(data: draft, encoding: .utf8))
    let eightBit = source.replacingOccurrences(of: #""bits":4"#, with: #""bits":8"#)
    let biased = eightBit.replacingOccurrences(
      of: #""model_type":"llama""#,
      with: #""model_type":"llama","attention_bias":true,"mlp_bias":true"#)
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: Data(biased.utf8), modelBytes: 1_000, contextLength: 512)
    // Four attention projections and three feed-forward projections retain their BF16 biases.
    let biases: Int64 = 30 * 2 * (3 * 576 + 2 * 192 + 2 * 1_536)
    let padding = try XCTUnwrap(estimate.allocatorPaddingBytes)
    expect(estimate.modelBytes + padding) == 152_855_168 + biases
  }

  func testLlamaDefaultsToTiedEmbeddings() throws {
    let source = try XCTUnwrap(String(data: draft, encoding: .utf8))
    func estimate(_ replacement: String) throws -> ChatMemoryEstimate {
      let json = source.replacingOccurrences(of: #""tie_word_embeddings":true,"#, with: replacement)
      return try ChatMemoryEstimate.estimate(
        metadata: Data(json.utf8), modelBytes: 1_000, contextLength: 512)
    }
    expect(try estimate("")) == (try estimate(#""tie_word_embeddings":true,"#))
    expect(try estimate(#""tie_word_embeddings":false,"#).allocatorPaddingBytes) == nil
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
