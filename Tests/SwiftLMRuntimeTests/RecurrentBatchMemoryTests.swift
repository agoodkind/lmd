//
//  RecurrentBatchMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class RecurrentBatchMemoryTests: XCTestCase {
  func testDenseStoredBatchesReserveScalesAndExpandedRows() throws {
    for format in [ChatLoadOptions.KVFormat.int8, .bf16] {
      let source = try XCTUnwrap(String(data: ChatMemoryFixtures.dense, encoding: .utf8))
      let metadata = Data(source.replacingOccurrences(of: "llama", with: "qwen2").utf8)
      func estimate(_ slots: Int) throws -> ChatMemoryEstimate {
        try ChatMemoryEstimate.estimate(
          metadata: metadata,
          modelBytes: 1_000,
          contextLength: 256,
          options: ChatLoadOptions(kvFormat: format, parallel: slots))
      }
      let serial = try estimate(1)
      let batch = try estimate(2)
      let expanded: Int64 = 256 * 2 * 64 * 4
      let workspace = 2 * (2 * serial.cacheBytes + expanded)
      expect(batch.prefillBytes) == 2 * serial.prefillBytes + workspace
      expect(batch.decodeBytes) == 2 * serial.decodeBytes + workspace
    }
  }

  func testQwenParallelRecurrentBatchReservesPackingWorkspace() throws {
    for family in ["qwen3_5", "qwen3_5_moe", "qwen3_next"] {
      let metadata = Data(
        """
        {"model_type":"\(family)","hidden_size":16,"vocab_size":32,"intermediate_size":32,
         "num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
         "linear_num_value_heads":2,"linear_num_key_heads":1,"linear_conv_kernel_dim":3,
         "linear_value_head_dim":8,"linear_key_head_dim":8,"full_attention_interval":4,
         "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":16,
         "shared_expert_intermediate_size":16}
        """.utf8)

      func estimate(
        _ parallel: Int,
        state: ChatLoadOptions.StateFormat,
        attention: ChatLoadOptions.KVFormat? = nil
      ) throws -> ChatMemoryEstimate {
        try ChatMemoryEstimate.estimate(
          metadata: metadata,
          modelBytes: 1_000,
          contextLength: 512,
          options: ChatLoadOptions(kvFormat: attention, stateFormat: state, parallel: parallel))
      }
      let serial = try estimate(1, state: .fp32)
      let batched = try estimate(2, state: .fp32)
      // One full attention layer and three gated delta layers.
      let attentionBytes: Int64 = 512 * 2 * 8 * 2
      let convolutionBytes: Int64 = (2 * 8 + 2 * 8) * (3 - 1) * 2
      let deltaBytes: Int64 = 2 * 8 * 8 * 4
      expect(serial.cacheBytes) == attentionBytes + 3 * (convolutionBytes + deltaBytes)
      // Each row keeps its resident cache. The model also needs both temporary copies
      // while packing attention and updating the recurrent layer.
      let packing = 2 * 2 * serial.cacheBytes
      expect(batched.cacheBytes) == 2 * serial.cacheBytes
      expect(batched.prefillBytes) == 2 * serial.prefillBytes + packing
      expect(batched.decodeBytes) == 2 * serial.decodeBytes + packing

      let serialBF16 = try estimate(1, state: .bf16)
      let parallelBF16 = try estimate(2, state: .bf16)
      let packingBF16 = 2 * 2 * serialBF16.cacheBytes
      expect(serialBF16.cacheBytes) < serial.cacheBytes
      expect(serialBF16.cacheBytes) == attentionBytes + 3 * (convolutionBytes + deltaBytes / 2)
      expect(parallelBF16.cacheBytes) == 2 * serialBF16.cacheBytes
      expect(parallelBF16.prefillBytes) == 2 * serialBF16.prefillBytes + packingBF16
      expect(parallelBF16.decodeBytes) == 2 * serialBF16.decodeBytes + packingBF16

      for format in [ChatLoadOptions.KVFormat.bf16, .int8] {
        let serialStored = try estimate(1, state: .bf16, attention: format)
        let parallelStored = try estimate(2, state: .bf16, attention: format)
        // Each row can expand one FP32 copy of the 512-token key and value history.
        let expandedPerRow: Int64 = 512 * 2 * 8 * 4
        let storedPacking = 2 * (2 * serialStored.cacheBytes + expandedPerRow)
        expect(parallelStored.cacheBytes) == 2 * serialStored.cacheBytes
        expect(parallelStored.prefillBytes) == 2 * serialStored.prefillBytes + storedPacking
        expect(parallelStored.decodeBytes) == 2 * serialStored.decodeBytes + storedPacking
      }
    }
  }
}
