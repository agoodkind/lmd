//
//  DeepSeekMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLXLLM
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

struct IndexedWeight {
  let name: String
  let dtype: String
  let size: Int
  let shape: [Int]?

  init(name: String, dtype: String, size: Int, shape: [Int]? = nil) {
    self.name = name
    self.dtype = dtype
    self.size = size
    self.shape = shape
  }
}

func writeIndexedWeights(_ tensors: [IndexedWeight], in directory: URL) throws {
  struct Tensor: Encodable {
    let dtype: String
    let dataOffsets: [Int]
    let shape: [Int]?
  }
  var payload = 0
  var fields: [String: Tensor] = [:]
  for weight in tensors {
    let end = payload + weight.size
    fields[weight.name] = Tensor(
      dtype: weight.dtype, dataOffsets: [payload, end], shape: weight.shape)
    payload = end
  }
  let encoder = JSONEncoder()
  encoder.keyEncodingStrategy = .convertToSnakeCase
  let header = try encoder.encode(fields)
  let length = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
  try (length + header + Data(count: payload)).write(
    to: directory.appendingPathComponent("model.safetensors"))
}

// MARK: - DeepSeekMemoryTests

final class DeepSeekMemoryTests: XCTestCase {
  private let fixture = """
    {"model_type":"deepseek_v4","architectures":["DeepseekV4ForCausalLM"],
     "attention_bias":false,"torch_dtype":"bfloat16","tie_word_embeddings":false,
     "hidden_act":"silu","swiglu_limit":10,"hidden_size":16,"vocab_size":32,
     "num_hidden_layers":3,"num_nextn_predict_layers":1,"compress_ratios":[0,4,128,0],
     "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
     "o_groups":2,"q_lora_rank":8,"o_lora_rank":8,"sliding_window":6,
     "index_head_dim":4,"index_n_heads":2,"index_topk":2,
     "hc_mult":2,"hc_sinkhorn_iters":2,"hc_eps":1e-6,"rms_norm_eps":1e-6,
     "max_position_embeddings":512,"qk_rope_head_dim":4,"rope_theta":10000,
     "compress_rope_theta":160000,"rope_scaling":{"type":"yarn","factor":16,
     "original_max_position_embeddings":64,"beta_fast":32,"beta_slow":1},
     "moe_intermediate_size":32,"n_routed_experts":4,"n_shared_experts":1,
     "num_experts_per_tok":2,"num_hash_layers":1,"norm_topk_prob":true,
     "scoring_func":"sqrtsoftplus","topk_method":"noaux_tc","routed_scaling_factor":1.5}
    """

  private func estimate(
    length: Int? = 8,
    options: ChatLoadOptions? = nil,
    settings: String? = nil,
    weights: Int64 = 1_000
  ) throws -> ChatMemoryEstimate {
    try ChatMemoryEstimate.estimate(
      metadata: Data((settings ?? fixture).utf8),
      modelBytes: weights,
      contextLength: length,
      options: options)
  }

  func testRegisteredFlashBuildsAGroupedOutputProjectionForEachLayer() async throws {
    await LMDModelTypes.register()
    let model = try await LLMTypeRegistry.shared.createModel(
      configuration: Data(fixture.utf8), modelType: "deepseek_v4")
    let projections = model.parameters().flattened().filter { $0.0.hasSuffix(".wo_a.weight") }
    expect(projections.map(\.1.shape)) == Array(repeating: [2, 8, 8], count: 3)
    expect(try model.newCache(parameters: nil).count) == 3
  }

  func testFlashSharesLocalKeysAndValuesAndRetainsBothOverlappingPools() throws {
    let result = try estimate()
    let local: Int64 = 3 * 6 * 8 * 2
    // The indexer and attention pools each store two groups, three pending rows and one overlap.
    let completed: Int64 = 2 * (8 + 4) * 2
    let pending: Int64 = 3 * 2 * 2 * (8 + 4) * 2
    let previous: Int64 = 4 * 2 * (8 + 4) * 2
    let longGroup: Int64 = 8 * 2 * 8 * 2
    expect(result.cacheBytes) == local + completed + pending + previous + longGroup
    expect(result.kvBits) == 16
    expect(result.promptSnapshotBytes) == nil
    expect(result.historySnapshotBytes) == nil
    expect(result.isLowerBound) == false
    let three = try estimate(length: 3)
    expect(three.cacheBytes) == 3 * 3 * 8 * 2 + pending + 3 * 2 * 8 * 2
    let full = try estimate(length: 128)
    let indexed: Int64 = 32 * (8 + 4) * 2
    let compressed: Int64 = 8 * 2 + 127 * 2 * 8 * 2
    expect(full.cacheBytes) == local + indexed + pending + previous + compressed
    let withoutHead = fixture.replacingOccurrences(of: "[0,4,128,0]", with: "[0,4,128]")
    expect(try self.estimate(settings: withoutHead)) == result
  }

  func testProAccountsForBothInitialCompressionPools() throws {
    let pro = fixture.replacingOccurrences(of: "[0,4,128,0]", with: "[128,128,4,0]")
    for tokens in [127, 128, 133] {
      let flash = try estimate(length: tokens)
      let result = try estimate(length: tokens, settings: pro)
      let extraRows = tokens / 128 + 2 * min(tokens, 127)
      expect(result.cacheBytes) == flash.cacheBytes + Int64(extraRows * 8 * 2)
    }
  }

  func testFlashBoundsContextAndSharesWeightsBetweenParallelRequests() throws {
    let automatic = try estimate(length: nil)
    expect(automatic.contextLength) == 512
    expect(try self.estimate(length: 513)) == automatic
    let active = try estimate(length: 64, options: .init(prefillSize: 8))
    let parallel = try estimate(length: 64, options: .init(prefillSize: 8, parallel: 2))
    expect(parallel.cacheBytes) == 2 * active.cacheBytes
    let frequencies: Int64 = 3 * (4 / 2) * 4
    let shared = active.modelBytes + frequencies
    expect(active.modelBytes) == 1_000
    expect(parallel.totalBytes - shared) == 2 * (active.totalBytes - shared)
    let paused = try estimate(length: 64, options: .init(prefillSize: 8, preemption: true))
    expect(paused.cacheBytes) == 3 * active.cacheBytes
    expect(paused.totalBytes) > active.totalBytes + 2 * active.cacheBytes
    let narrower = try estimate(length: 64, options: .init(prefillSize: 1))
    expect(narrower.prefillBytes) < active.prefillBytes
    let larger = fixture.replacingOccurrences(
      of: #""moe_intermediate_size":32"#, with: #""moe_intermediate_size":4096"#)
    let experts = try estimate(length: 64, options: .init(prefillSize: 8), settings: larger)
    expect(experts.cacheBytes) == active.cacheBytes
    expect(experts.prefillBytes) > active.prefillBytes
    let streams = fixture.replacingOccurrences(of: #""hc_mult":2"#, with: #""hc_mult":4"#)
    expect(try self.estimate(settings: streams).prefillBytes) > (try estimate().prefillBytes)
  }

  func testFlashCoversMeasuredPeaksBeforeAndAfterAttentionTiling() throws {
    let settings = """
      {
      "model_type":"deepseek_v4","architectures":["DeepseekV4ForCausalLM"],"hidden_size":32,
      "num_hidden_layers":3,"vocab_size":64,"num_attention_heads":2,"num_key_value_heads":1,
      "head_dim":32,"qk_rope_head_dim":8,"q_lora_rank":32,"o_lora_rank":32,"o_groups":2,
      "sliding_window":4,"compress_ratios":[0,4,128,0],"num_nextn_predict_layers":1,
      "rope_theta":10000,"compress_rope_theta":160000,
      "rope_scaling":{"type":"yarn","beta_fast":32,"beta_slow":1,"factor":16,
       "original_max_position_embeddings":65536},
      "index_n_heads":1,"index_head_dim":32,"index_topk":2,"max_position_embeddings":512,
      "hc_mult":4,"hc_sinkhorn_iters":4,"hc_eps":0.000001,"rms_norm_eps":0.000001,
      "hidden_act":"silu","swiglu_limit":10,"moe_intermediate_size":32,"n_routed_experts":4,
      "n_shared_experts":1,"num_experts_per_tok":2,"num_hash_layers":1,
      "scoring_func":"sqrtsoftplus","topk_method":"noaux_tc","norm_topk_prob":true,
      "routed_scaling_factor":1.5,"attention_bias":false,"tie_word_embeddings":false,
      "quantization":{"group_size":32,"mode":"affine","bits":4,
       "model.layers.1.ffn.switch_mlp.gate_proj":{"group_size":32,"bits":4,"mode":"mxfp4"},
       "model.layers.0.ffn.switch_mlp.gate_proj":{"group_size":32,"bits":4,"mode":"mxfp4"},
       "model.layers.0.ffn.switch_mlp.up_proj":{"group_size":32,"bits":4,"mode":"mxfp4"},
       "model.layers.0.ffn.switch_mlp.down_proj":{"group_size":32,"bits":4,"mode":"mxfp4"},
       "model.layers.1.ffn.switch_mlp.up_proj":{"group_size":32,"bits":4,"mode":"mxfp4"},
       "model.layers.1.ffn.switch_mlp.down_proj":{"group_size":32,"bits":4,"mode":"mxfp4"},
       "model.layers.2.ffn.switch_mlp.gate_proj":{"group_size":32,"bits":4,"mode":"mxfp4"},
       "model.layers.2.ffn.switch_mlp.up_proj":{"group_size":32,"bits":4,"mode":"mxfp4"},
       "model.layers.2.ffn.switch_mlp.down_proj":{"group_size":32,"bits":4,"mode":"mxfp4"}},
      "dtype":"float32","eos_token_id":0,"bos_token_id":1}
      """
    // The broker recorded these allocator peaks for the mixed affine and MXFP4 checkpoint.
    let peaks: [(step: Int, bytes: Int64)] = [
      (4, 488_032), (16, 955_128), (32, 1_356_640), (64, 1_410_960), (128, 1_867_928),
    ]
    for peak in peaks {
      let result = try estimate(
        length: 256,
        options: .init(languageOnly: true, prefillSize: peak.step, parallel: 1),
        settings: settings,
        weights: 295_380)
      expect(result.cacheBytes) == 55_808
      expect(result.totalBytes) >= peak.bytes
    }
  }

  func testRepeatedLayersShareAnEvaluationOnlyForShortForwards() throws {
    let layers = fixture.replacingOccurrences(
      of: #""num_hidden_layers":3"#, with: #""num_hidden_layers":4"#)
    let extra = layers.replacingOccurrences(of: "[0,4,128,0]", with: "[0,4,4,128,0]")
    func extraWorkspace(step: Int) throws -> Int64 {
      let options = ChatLoadOptions(prefillSize: step)
      let first = try estimate(length: 512, options: options)
      let second = try estimate(length: 512, options: options, settings: extra)
      let addedCache = second.cacheBytes - first.cacheBytes
      let frequencies: Int64 = (4 / 2) * 4
      return second.prefillBytes - first.prefillBytes - addedCache - frequencies
    }
    expect(try extraWorkspace(step: 16)) > 0
    expect(try extraWorkspace(step: 512)) == 0
  }

  func testFlashRejectsInvalidMetadataAndCheckedArithmeticOverflow() {
    for (key, value) in [
      ("[0,4,128,0]", "[0,4]"), ("[0,4,128,0]", "[0,4,128,4]"),
      ("[0,4,128,0]", "[0,8,128]"), ("[0,4,128,0]", "[128,4,128]"),
      (#""index_head_dim":4"#, #""index_head_dim":0"#),
      (#""num_experts_per_tok":2"#, #""num_experts_per_tok":5"#),
      (#""o_groups":2"#, #""o_groups":3"#),
      (#""hidden_size":16"#, #""hidden_size":7168"#),
      (#""torch_dtype":"bfloat16""#, #""torch_dtype":"int8""#),
    ] {
      let changed = fixture.replacingOccurrences(of: key, with: value)
      expect(try self.estimate(settings: changed)).to(throwError(), description: key)
    }
    expect(try self.estimate(options: .init(parallel: .max))).to(throwError())
    expect(try self.estimate(weights: .max)).to(throwError())
    expect(try self.estimate(length: 0)).to(throwError())
  }

  func testFlashRejectsStorageAndDecodingModesThatReplaceItsCache() {
    for options in [
      ChatLoadOptions(kvFormat: .int8), .init(kvBits: .four), .init(turboKV: true),
      .init(stateFormat: .bf16), .init(activeKVDiskMB: 32), .init(promptCacheDiskMB: 1),
      .init(promptCacheEntries: 2), .init(speculation: .mtp), .init(draftModel: "/draft"),
      .init(prefillBackend: .coreML), .init(streamExperts: true),
    ] {
      expect(try self.estimate(options: options)).to(throwError())
    }
  }

  func testAutomaticFlashAdmissionIncludesSafetensorPaddingAndModelContext() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let model = ModelDescriptor(id: "tiny", displayName: "tiny", path: root.path, sizeBytes: 42_000)
    try Data(fixture.utf8).write(to: root.appendingPathComponent("config.json"))
    expect(try ChatMemoryEstimate.defaultMLX(model)).to(throwError())
    let weights: [IndexedWeight] = [
      .init(name: "model.norm.weight", dtype: "BF16", size: 40_000),
      .init(name: "model.layers.0.attn.attn_sink", dtype: "F32", size: 8),
      .init(name: "model.layers.1.ffn.gate.weight", dtype: "F32", size: 256),
      .init(name: "model.layers.1.attn_hc.fn", dtype: "F32", size: 1_024),
      .init(name: "model.hc_head.scale", dtype: "F32", size: 4),
      .init(name: "mtp.head.weight", dtype: "F32", size: 32_768),
      .init(name: "model.mtp.norm.weight", dtype: "F32", size: 64),
    ]
    try writeIndexedWeights(weights, in: root)
    let result = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    let resident: Int64 = 40_000 + 8 + 256 + 1_024 + 4
    let explicit = try estimate(length: 512, weights: resident)
    expect(result.contextLength) == 512
    expect(result.modelBytes) == resident
    expect(result.allocatorPaddingBytes) == 25_536
    expect(result.totalBytes) == explicit.totalBytes + 25_536
    expect(result.kvBits) == 16
    for name in ["model.embed_tokens.weight", "model.layers.0.attn.wkv.scales"] {
      let projection = IndexedWeight(name: name, dtype: "F32", size: 64)
      try writeIndexedWeights(weights + [projection], in: root)
      let wide = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
      expect(wide.kvBits) == 32
      expect(wide.cacheBytes) == 2 * result.cacheBytes
    }
  }
}
