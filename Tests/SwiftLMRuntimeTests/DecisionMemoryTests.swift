//
//  DecisionMemoryTests.swift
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

final class DecisionMemoryTests: XCTestCase {
  private func estimate(_ mode: String, step: Int, length: Int? = nil) throws -> ChatMemoryEstimate
  {
    let metadata = Data(
      """
      {"model_type":"qwen3_5","vision_config":{
       "patch_size":14,"spatial_merge_size":1,"temporal_patch_size":2,
       "hidden_size":64,"intermediate_size":128,"num_heads":1,"out_hidden_size":64},
       "text_config":{"model_type":"qwen3_5_text",
       "max_position_embeddings":4096,"dtype":"float32","hidden_size":64,
       "num_attention_heads":4,"num_key_value_heads":2,"num_hidden_layers":2,
       "layer_types":["full_attention","full_attention"],"head_dim":32,
       "intermediate_size":128,"vocab_size":576}}
      """.utf8)
    let decision = Data(
      """
      {"format_id":"d3-code-readout-v1","attention_mode":"\(mode)"}
      """.utf8)
    let result = try ChatMemoryEstimate.estimateDecision(
      metadata: metadata,
      decision: decision,
      modelBytes: 500_000,
      contextLength: length,
      options: ChatLoadOptions(prefillSize: step))
    return try XCTUnwrap(result)
  }

  func testFullAttentionReservesTheWholePromptRegardlessOfPrefillSize() throws {
    let mode = "noncausal_full_attention"
    let full = try estimate(mode, step: 16)
    let single = try estimate(mode, step: 1)
    expect(try self.estimate(mode, step: 13)) == single
    expect(single.prefillBytes) < full.prefillBytes
    expect(full.contextLength) == 4_096
    let wider = try estimate(mode, step: 512)
    expect(wider.totalBytes) > full.totalBytes
    let wideScores: Int64 = 512 * 4_096 * (4 * 4 * 2 + 1)
    let narrowScores: Int64 = 16 * 4_096 * (4 * 4 * 2 + 1)
    let outputs: Int64 = 2 * (512 - 16) * 4 * 32 * 4
    let extra = wideScores - narrowScores + outputs
    expect(wider.prefillBytes - full.prefillBytes) == extra
    let capped = try estimate(mode, step: 16, length: 512)
    expect(capped.totalBytes) < full.totalBytes
    expect(full.prefillBytes) >= 4_096 * 64 * 4
    expect(full.decodeBytes) == 0
    expect(full.cacheBytes) == 0
    expect(try self.estimate("unknown", step: 16)).to(throwError())
  }

  func testConsecutiveLinearLayersReserveThroughTheNextAttentionEvaluation() throws {
    let metadata = Data(
      """
      {"model_type":"qwen3_5","vision_config":{
       "patch_size":14,"spatial_merge_size":1,"temporal_patch_size":2,
       "hidden_size":64,"intermediate_size":128,"num_heads":1,"out_hidden_size":64},
       "text_config":{"model_type":"qwen3_5_text",
       "max_position_embeddings":4096,"dtype":"float32","hidden_size":64,
       "num_attention_heads":4,"num_key_value_heads":2,"num_hidden_layers":4,
       "layer_types":["linear_attention","linear_attention","full_attention","full_attention"],
       "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_conv_kernel_dim":4,
       "linear_key_head_dim":32,"linear_value_head_dim":32,
       "head_dim":32,"intermediate_size":128,"vocab_size":576}}
      """.utf8)
    let head = Data(
      #"{"format_id":"d3-code-readout-v1","attention_mode":"noncausal_full_attention"}"#.utf8)
    // MLX recorded these peaks on the four-layer FP32 fixture before any reload adjustment.
    struct Sample {
      let context: Int
      let step: Int
      let peak: Int64
    }
    let cases: [Sample] = [
      .init(context: 320, step: 1, peak: 6_858_552),
      .init(context: 320, step: 512, peak: 13_613_020),
      .init(context: 1_024, step: 1, peak: 19_987_432),
      .init(context: 1_024, step: 512, peak: 24_472_408),
      .init(context: 2_048, step: 4, peak: 45_366_240),
      .init(context: 4_096, step: 512, peak: 134_126_092),
    ]
    for sample in cases {
      let result = try ChatMemoryEstimate.estimateDecision(
        metadata: metadata,
        decision: head,
        modelBytes: 1_557_829,
        contextLength: sample.context,
        options: ChatLoadOptions(prefillSize: sample.step))
      let reservation = try XCTUnwrap(result)
      expect(reservation.totalBytes) >= sample.peak
    }
  }

  func testCausalReadoutReservesTheFullPromptWithoutRetainingAttentionHistory() throws {
    let causal = try estimate("causal", step: 16)
    let full = try estimate("noncausal_full_attention", step: 16)
    expect(causal.prefillBytes) == full.prefillBytes
    expect(causal.cacheBytes) == 0
    expect(causal.totalBytes) == causal.modelBytes + causal.prefillBytes
  }
}
