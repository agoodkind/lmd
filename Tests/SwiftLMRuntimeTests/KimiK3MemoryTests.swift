//
//  KimiK3MemoryTests.swift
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

final class KimiK3MemoryTests: XCTestCase {
  private func metadata(indexed: Bool) -> Data {
    let model = indexed ? "kimi_k31" : "kimi_k3"
    let index =
      indexed
      ? #""dsa_config":{"dsa_layers":[2],"index_num_heads":2,"index_head_dim":3,"index_topk":2},"#
      : ""
    let json = """
      {"model_type":"\(model)","dtype":"float32","text_config":{
        "vocab_size":7,"hidden_size":4,"num_hidden_layers":2,"intermediate_size":6,
        "max_position_embeddings":64,"num_attention_heads":2,"q_lora_rank":3,"kv_lora_rank":3,
        "qk_nope_head_dim":2,"qk_rope_head_dim":1,"v_head_dim":2,"mla_use_output_gate":true,
        \(index)"linear_attn_config":{"kda_layers":[1],"full_attn_layers":[2],
          "num_heads":1,"head_dim":2,"short_conv_kernel_size":2,"gate_lower_bound":-4}
      }}
      """
    return Data(json.utf8)
  }

  func testKimiReservesSeparateLatentIndexAndRecurrentState() throws {
    let plain = try ChatMemoryEstimate.estimate(
      metadata: metadata(indexed: false), modelBytes: 1_000, contextLength: 4)
    let indexed = try ChatMemoryEstimate.estimate(
      metadata: metadata(indexed: true), modelBytes: 1_000, contextLength: 128)
    let convolution: Int64 = 3 * 2 * 4
    let recurrent: Int64 = 2 * 2 * 4
    let latent: Int64 = 256 * (3 + 1) * 4
    let index: Int64 = 256 * 3 * 4
    expect(plain.cacheBytes) == convolution + recurrent + latent
    expect(indexed.cacheBytes) == plain.cacheBytes + index
    expect(indexed.contextLength) == 64
    expect(indexed.prefillBytes) > indexed.cacheBytes
    expect(indexed.promptSnapshotBytes) == nil
  }

  func testKimiRejectsUnsupportedCacheOverrides() {
    expect {
      try ChatMemoryEstimate.estimate(
        metadata: self.metadata(indexed: true),
        modelBytes: 1_000,
        contextLength: 4,
        options: ChatLoadOptions(kvFormat: .int8))
    }.to(throwError())
  }
}
