//
//  GLM5NextMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class GLM5NextMemoryTests: XCTestCase {
  private let text = """
    {"model_type":"glm5_next_text","dtype":"bfloat16","num_hidden_layers":2,"hidden_size":32,
     "vocab_size":64,"max_position_embeddings":512,"num_attention_heads":2,"num_key_value_heads":2,
     "layer_types":["linear_attention","deepseek_sparse_attention"],"indexer_types":["full","full"],
     "mlp_layer_types":["dense","sparse"],"first_k_dense_replace":1,
     "linear_attn_config":{"kda_layers":[0],"full_attn_layers":[1],"num_heads":2,
      "head_dim":8,"gate_lower_bound":-5,"short_conv_kernel_size":4},
     "q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":8,"qk_head_dim":8,"v_head_dim":8,
     "qk_rope_head_dim":0,"mla_use_nope":true,"index_kpool":4,"index_kpool_compress":true,
     "index_kpool_always_select_tail":true,"index_n_heads":2,"index_head_dim":8,"index_topk":8,
     "hc_mult":2,"hc_eps":1e-6,"hc_sinkhorn_iters":4,"mhc":true,"rms_norm_eps":1e-5,
     "hidden_act":"silu","swiglu_limit":10,"attention_bias":false,"tie_word_embeddings":false,
     "intermediate_size":64,"moe_intermediate_size":32,"n_routed_experts":4,"n_shared_experts":1,
     "num_experts_per_tok":2,"norm_topk_prob":true,"scoring_func":"sigmoid","topk_method":"noaux_tc",
     "routed_scaling_factor":2.5,"n_group":1,"topk_group":1,"moe_router_dtype":"float32",
     "num_nextn_predict_layers":1}
    """

  private var wrapper: String {
    """
    {"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"],
     "vision_config":{},"text_config":\(text)}
    """
  }

  private func estimate(
    _ metadata: String, length: Int? = 8, options: ChatLoadOptions? = nil
  ) throws -> ChatMemoryEstimate {
    try ChatMemoryEstimate.estimate(
      metadata: Data(metadata.utf8), modelBytes: 1_000, contextLength: length, options: options)
  }

  func testKDAAndSparseAttentionUseDifferentHistoryLayouts() throws {
    let result = try estimate(wrapper)
    expect(try self.estimate(self.text)) == result
    let convolution: Int64 = 3 * 3 * 2 * 8 * 2
    let state: Int64 = 2 * 8 * 8 * 4
    let latent: Int64 = 8 * 16 * 2
    let pools: Int64 = 2 * 8 * 2
    let remainder: Int64 = 3 * 8 * 2 * 2
    let native = convolution + latent + pools + remainder
    expect(result.cacheBytes) == native + state
    expect(result.promptSnapshotBytes) == nil
    expect(result.kvBits) == 16
    let before = try estimate(text, length: 7)
    // The eighth token adds a latent row and one completed pooled key.
    expect(result.cacheBytes - before.cacheBytes) == (16 + 8) * 2
    let short = try estimate(text, length: 1)
    expect(short.cacheBytes) == state + convolution + 16 * 2 + 8 * 2 * 2
    let wide = text.replacingOccurrences(of: "bfloat16", with: "float32")
    expect(try self.estimate(wide).cacheBytes) == 2 * native + state
    let missing = text.replacingOccurrences(of: #""dtype":"bfloat16","#, with: "")
    expect(try self.estimate(missing).isLowerBound) == true
  }

  func testGLMContextLimitsAndIndependentRequests() throws {
    let full = try estimate(wrapper, length: nil)
    expect(full.contextLength) == 512
    expect(try self.estimate(self.wrapper, length: 1_024)) == full
    let parallel = try estimate(wrapper, length: 512, options: .init(parallel: 2))
    expect(parallel.cacheBytes) == 2 * full.cacheBytes
    expect(parallel.totalBytes) == 2 * full.totalBytes - full.modelBytes
    let suspended = try estimate(wrapper, length: 512, options: .init(preemption: true))
    expect(suspended.cacheBytes) == 3 * full.cacheBytes
    expect(suspended.totalBytes) > full.totalBytes + 2 * full.cacheBytes
    let larger = text.replacingOccurrences(
      of: #""index_n_heads":2"#, with: #""index_n_heads":32"#)
    let indexed = try estimate(larger, length: 512)
    expect(indexed.cacheBytes) == full.cacheBytes
    expect(indexed.prefillBytes) > full.prefillBytes
    let routed = text.replacingOccurrences(
      of: #""moe_intermediate_size":32"#, with: #""moe_intermediate_size":4096"#)
    let experts = try estimate(routed)
    // The model evaluates two selected experts and one shared expert per token.
    expect(experts.prefillBytes) >= 8 * 3 * 3 * 4_096 * 2
  }

  func testGLMRejectsInvalidSchedulesAndUnsupportedCacheControls() {
    for (key, value) in [
      (#""kda_layers":[0]"#, #""kda_layers":[1]"#), ("deepseek_sparse_attention", "full"),
      (#""index_kpool":4"#, #""index_kpool":2"#), (#""index_topk":8"#, #""index_topk":7"#),
      (#""short_conv_kernel_size":4"#, #""short_conv_kernel_size":0"#),
      (#""qk_rope_head_dim":0"#, #""qk_rope_head_dim":4"#), ("bfloat16", "int8"),
      ("Glm5NextForConditionalGeneration", "Glm4ForConditionalGeneration"),
    ] {
      let invalid = wrapper.replacingOccurrences(of: key, with: value)
      expect(try self.estimate(invalid)).to(throwError(), description: key)
    }
    for options in [
      ChatLoadOptions(stateFormat: .bf16), .init(kvBits: .four), .init(kvFormat: .int8),
      .init(turboKV: true), .init(activeKVDiskMB: 1), .init(promptCacheDiskMB: 1),
      .init(promptCacheEntries: 2), .init(speculation: .mtp), .init(draftModel: "/draft"),
      .init(streamExperts: true), .init(parallel: .max),
    ] {
      expect(try self.estimate(self.text, options: options)).to(throwError())
    }
  }

  func testGLMAutomaticLoadExcludesVisionAndMTPAndExpandsTheRouter() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let model = ModelDescriptor(id: "tiny", displayName: "tiny", path: root.path, sizeBytes: 41_000)
    try Data(wrapper.utf8).write(to: root.appendingPathComponent("config.json"))
    let fields = Data(
      """
      {"model.visual.norm.weight":{"dtype":"F32","data_offsets":[0,4]},
       "model.language_model.layers.2.eh_proj.weight":{"dtype":"F32","data_offsets":[4,8]},
       "model.language_model.layers.1.mlp.gate.weight":{"dtype":"U32","data_offsets":[8,72]},
       "model.language_model.layers.1.mlp.gate.scales":{"dtype":"BF16","data_offsets":[72,80]},
       "model.language_model.layers.1.mlp.gate.biases":{"dtype":"BF16","data_offsets":[80,88]},
       "model.layers.0.self_attn.A_log":{"dtype":"BF16","data_offsets":[88,92]},
       "model.layers.1.mlp.experts.0.up_proj.weight":{"dtype":"U32","data_offsets":[92,10092]},
       "model.layers.1.mlp.experts.1.up_proj.weight":{"dtype":"U32","data_offsets":[10092,20092]},
       "model.layers.1.mlp.experts.2.up_proj.weight":{"dtype":"U32","data_offsets":[20092,30092]},
       "model.layers.1.mlp.experts.3.up_proj.weight":{"dtype":"U32","data_offsets":[30092,40092]}}
      """.utf8)
    var length = UInt64(fields.count).littleEndian
    var shard = withUnsafeBytes(of: &length) { Data($0) }
    shard.append(fields)
    shard.append(Data(repeating: 0, count: 40_092))
    try shard.write(to: root.appendingPathComponent("model.safetensors"))
    let result = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    expect(result.modelBytes) == 40_000 + 4 * 32 * 4 + 2 * 4
    expect(result.allocatorPaddingBytes) == 25_536
    expect(result.kvBits) == 16
  }
}
