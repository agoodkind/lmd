//
//  MiniMaxMemoryTests.swift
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

final class MiniMaxMemoryTests: XCTestCase {
  private let text = """
    {"architectures":["MiniMaxM3SparseForCausalLM"],"hidden_size":16,"num_hidden_layers":2,
     "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"rotary_dim":4,
     "rope_theta":5000000,"rms_norm_eps":1e-6,"max_position_embeddings":512,"vocab_size":32,
     "intermediate_size":32,"dense_intermediate_size":64,"shared_intermediate_size":32,
     "n_shared_experts":1,"num_local_experts":4,"num_experts_per_tok":2,
     "moe_layer_freq":[0,1],"routed_scaling_factor":2,"sparse_attention_config":{
     "sparse_attention_freq":[0,1],"sparse_disable_index_value":[0,1],"sparse_index_dim":4,
     "sparse_num_index_heads":1,"sparse_topk_blocks":2,"sparse_block_size":4}}
    """

  private var nested: String {
    """
    {"model_type":"minimax_m3_vl","architectures":["MiniMaxM3SparseForConditionalGeneration"],
     "dtype":"bfloat16","vision_config":{},"text_config":\(text)}
    """
  }

  private func estimate(
    _ metadata: String,
    tokens: Int? = 8,
    options: ChatLoadOptions? = nil
  ) throws -> ChatMemoryEstimate {
    try ChatMemoryEstimate.estimate(
      metadata: Data(metadata.utf8), modelBytes: 1_000, contextLength: tokens, options: options)
  }

  func testNestedAndFlatTextReserveOneIndexKeyAndTwoFullCaches() throws {
    let result = try estimate(nested)
    let flat = #"{"model_type":"minimax_m3","torch_dtype":"bfloat16","# + String(text.dropFirst())
    expect(try self.estimate(flat)) == result
    let keysAndValues: Int64 = 2 * 2 * 8 * 2
    let indexKey: Int64 = 4 * 2
    expect(result.cacheBytes) == 256 * (keysAndValues + indexKey)
    expect(result.promptSnapshotBytes) == nil
    expect(result.kvBits) == 16
    let unknown = nested.replacingOccurrences(of: #""dtype":"bfloat16","#, with: "")
    let conservative = try estimate(unknown)
    expect(conservative.kvBits) == 32
    expect(conservative.cacheBytes) == 2 * result.cacheBytes
    expect(conservative.isLowerBound) == true
  }

  func testBlockSelectionRequiresIndexScoresOnlyBeyondTheBudget() throws {
    let wide = nested.replacingOccurrences(
      of: #""sparse_topk_blocks":2"#, with: #""sparse_topk_blocks":128"#)
    let short = try estimate(nested)
    expect(try self.estimate(wide)) == short
    let sparse = try estimate(nested, tokens: 129)
    let dense = try estimate(wide, tokens: 129)
    expect(sparse.cacheBytes) == dense.cacheBytes
    expect(sparse.prefillBytes) > dense.prefillBytes
    expect(sparse.decodeBytes) > dense.decodeBytes
    let routed = nested.replacingOccurrences(
      of: #""intermediate_size":32"#, with: #""intermediate_size":4096"#)
    let wider = routed.replacingOccurrences(
      of: #""shared_intermediate_size":32"#, with: #""shared_intermediate_size":4096"#)
    let experts = try estimate(wider)
    // Two routed experts and one shared expert each need gate, up and activation tensors.
    expect(experts.prefillBytes) >= 8 * 3 * 3 * 4_096 * 2
    expect(experts.cacheBytes) == short.cacheBytes
  }

  func testMiniMaxBoundsContextAndReservesEachLiveSlot() throws {
    let automatic = try estimate(nested, tokens: nil)
    expect(automatic.contextLength) == 512
    expect(try self.estimate(self.nested, tokens: 1_024)) == automatic
    let parallel = try estimate(nested, tokens: 512, options: .init(parallel: 2))
    expect(parallel.cacheBytes) == 2 * automatic.cacheBytes
    expect(parallel.totalBytes) == 2 * automatic.totalBytes - automatic.modelBytes
    let paused = try estimate(nested, tokens: 512, options: .init(preemption: true))
    expect(paused.cacheBytes) == 3 * automatic.cacheBytes
    let uneven = try estimate(nested, tokens: 512, options: .init(prefillSize: 250))
    expect(uneven.cacheBytes) == automatic.cacheBytes
    expect(uneven.prefillBytes) < automatic.prefillBytes
  }

  func testBalancedChunksShareCachePages() throws {
    let extended = nested.replacingOccurrences(
      of: #""max_position_embeddings":512"#, with: #""max_position_embeddings":768"#)
    let result = try estimate(extended, tokens: 768, options: .init(prefillSize: 512))
    let keysAndValues: Int64 = 2 * 2 * 8 * 2
    let indexKey: Int64 = 4 * 2
    expect(result.cacheBytes) == 768 * (keysAndValues + indexKey)
  }

  func testMiniMaxRejectsMalformedSchedulesAndIncompatibleModes() {
    for (key, value) in [
      ("[0,1]", "[1]"), ("[0,1]", "[0,3]"),
      (#""n_shared_experts":1"#, #""n_shared_experts":2"#),
      (#""sparse_block_size":4"#, #""sparse_block_size":0"#),
      (#""sparse_num_index_heads":1"#, #""sparse_num_index_heads":3"#),
      (#""num_experts_per_tok":2"#, #""num_experts_per_tok":6"#),
      (#""dtype":"bfloat16""#, #""dtype":"int8""#),
    ] {
      let invalid = nested.replacingOccurrences(of: key, with: value)
      expect(try self.estimate(invalid)).to(throwError(), description: key)
    }
    for options in [
      ChatLoadOptions(kvBits: .four), .init(kvFormat: .int8), .init(turboKV: true),
      .init(promptCacheDiskMB: 1), .init(promptCacheEntries: 2), .init(activeKVDiskMB: 4),
      .init(draftModel: "/draft"), .init(speculation: .mtp), .init(streamExperts: true),
      .init(prefillBackend: .coreML), .init(parallel: .max),
    ] {
      expect(try self.estimate(self.nested, options: options)).to(throwError())
    }
  }

  func testAutomaticMiniMaxAdmissionSkipsMediaAndRespectsFP32Norms() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let model = ModelDescriptor(
      id: "tiny", displayName: "tiny", path: directory.path, sizeBytes: 84_000)
    try Data(nested.utf8).write(to: directory.appendingPathComponent("config.json"))
    let fields = Data(
      """
      {"language_model.model.norm.weight":{"dtype":"F32","data_offsets":[0,64]},
       "language_model.model.embed_tokens.weight":{"dtype":"U32","data_offsets":[64,40064]},
       "vision_tower.patch.weight":{"dtype":"BF16","data_offsets":[40064,80064]}}
      """.utf8)
    var length = UInt64(fields.count).littleEndian
    var shard = withUnsafeBytes(of: &length) { Data($0) }
    shard.append(fields)
    shard.append(Data(repeating: 0, count: 80_064))
    try shard.write(to: directory.appendingPathComponent("model.safetensors"))
    let result = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    expect(result.modelBytes) == 40_064
    expect(result.allocatorPaddingBytes) == 25_536
    expect(result.kvBits) == 32
  }
}
