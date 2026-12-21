//
//  DeepSeekV41MemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLXLLM
import MLXLMCommon
import MLXVLM
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class DeepSeekV41MemoryTests: XCTestCase {
  private let fixture = """
    {"model_type":"deepseek_v41","hidden_size":32,"num_hidden_layers":6,"vocab_size":64,
     "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"qk_rope_head_dim":8,
     "q_lora_rank":32,"o_lora_rank":32,"o_groups":2,"sliding_window":4,
     "compress_ratios":[0,2,2,1,1,1,0,0,0],"kv_source_layer_ids":[1,3],
     "index_source_layer_ids":[1,3,5],"candidate_source_layer_id":3,
     "candidate_topk_blocks":1,"candidate_block_size":2,"index_n_heads":1,
     "index_head_dim":32,"index_topk":2,"num_nextn_predict_layers":3,"rope_theta":10000,
     "compress_rope_theta":160000,"max_position_embeddings":512,"hc_mult":4,
     "hc_sinkhorn_iters":4,"hc_eps":1e-6,"rms_norm_eps":1e-20,"hidden_act":"silu",
     "swiglu_limit":10,"moe_intermediate_size":32,"n_routed_experts":4,"n_shared_experts":1,
     "num_experts_per_tok":2,"scoring_func":"sqrtsoftplus","topk_method":"noaux_tc",
     "norm_topk_prob":true,"routed_scaling_factor":1.5,"attention_bias":false,
     "tie_word_embeddings":false,"engram_layer_ids":[1],"engram_num_embeddings":[24],
     "engram_max_ngram_size":3,"engram_vocab_size":11,"engram_n_heads":1,
     "engram_head_dim":32,"engram_pad_token_id":2,"engram_compressed_vocab_size":64}
    """

  private func estimate(
    _ metadata: String,
    length: Int? = 9,
    options: ChatLoadOptions? = nil
  ) throws -> ChatMemoryEstimate {
    try ChatMemoryEstimate.estimate(
      metadata: Data(metadata.utf8), modelBytes: 1_000, contextLength: length, options: options)
  }

  func testOnlySourceLayersOwnSharedHistory() throws {
    let active = try estimate(fixture)
    let local: Int64 = 6 * 4 * 32 * 4
    let sources: Int64 = (4 + 9) * (32 + 32) * 4
    let pending: Int64 = 2 * 32 * 4
    let history: Int64 = 2 * 8
    expect(active.cacheBytes) == local + sources + pending + history
    expect(active.promptSnapshotBytes) == nil
    let fewer = fixture.replacingOccurrences(of: "[1,3,5]", with: "[1,3]")
    expect(try self.estimate(fewer).cacheBytes) == active.cacheBytes
    let more = fixture.replacingOccurrences(of: "[1,3]", with: "[1,2,3]")
      .replacingOccurrences(of: "[1,3,5]", with: "[1,2,3,5]")
    let another = try estimate(more)
    expect(another.cacheBytes) == active.cacheBytes + pending + 4 * 64 * 4
    let flat = fixture.replacingOccurrences(of: "deepseek_v41", with: "deepseek_v41_text")
    let nested = """
      {"model_type":"deepseek_v41","torch_dtype":"bfloat16","text_config":\(flat)}
      """
    let half = try estimate(nested)
    expect(half.cacheBytes) == (local + sources) / 2 + pending + history
    expect(half.kvBits) == 16
    expect(active.kvBits) == 32
    let parallel = try estimate(fixture, options: .init(parallel: 2))
    expect(parallel.cacheBytes) == 2 * active.cacheBytes
    expect(parallel.totalBytes) == 2 * active.totalBytes - active.modelBytes
    let paused = try estimate(fixture, options: .init(preemption: true))
    expect(paused.cacheBytes) == 3 * active.cacheBytes
  }

  func testContextAndUnsupportedControls() throws {
    let automatic = try estimate(fixture, length: nil)
    expect(automatic.contextLength) == 512
    expect(try self.estimate(self.fixture, length: 1_024)) == automatic
    let cap = try estimate(fixture)
    expect(automatic.prefillBytes) > cap.prefillBytes
    for setting in [
      ChatLoadOptions(kvBits: .four), .init(kvFormat: .int8), .init(turboKV: true),
      .init(stateFormat: .bf16), .init(promptCacheDiskMB: 1), .init(promptCacheEntries: 2),
      .init(activeKVDiskMB: 1), .init(speculation: .mtp), .init(draftModel: "/draft"),
      .init(prefillBackend: .coreML), .init(streamExperts: true), .init(parallel: .max),
    ] {
      expect(try self.estimate(self.fixture, options: setting)).to(throwError())
    }
    for (original, invalid) in [
      ("[1,3]", "[1]"), ("[1,3,5]", "[1,5]"), ("[1,3]", "[1,1,3]"),
      ("[0,2,2,1", "[0,2,3,1"), ("[24]", "[23]"),
    ] {
      let bad = fixture.replacingOccurrences(of: original, with: invalid)
      expect(try self.estimate(bad)).to(throwError())
    }
  }

  func testAutomaticAdmissionChecksEngramMapAndSkipsVision() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let model = ModelDescriptor(id: "tiny", displayName: "tiny", path: root.path, sizeBytes: 48_000)
    let metadata = fixture.replacingOccurrences(
      of: #""model_type":"deepseek_v41""#, with: #""model_type":"deepseek_v41","dtype":"bfloat16""#)
    try Data(metadata.utf8).write(to: root.appendingPathComponent("config.json"))
    let experts = (0..<4).map { index in
      IndexedWeight(name: "layers.0.ffn.experts.\(index).w1.weight", dtype: "U32", size: 10_000)
    }
    let weights =
      experts + [
        .init(name: "vision.patch.weight", dtype: "F32", size: 2_000),
        .init(name: "layers.0.ffn.gate.bias_vl", dtype: "F32", size: 16),
        .init(name: "layers.0.ffn.gate.bias", dtype: "F32", size: 16),
        .init(name: "layers.0.hc_attn_scale", dtype: "F32", size: 12),
        .init(name: "layers.1.engram.q_weight", dtype: "F32", size: 512),
      ]
    try writeIndexedWeights(weights, in: root)
    let file = root.appendingPathComponent("engram_token_map.json")
    expect(try ChatMemoryEstimate.defaultMLX(model)).to(throwError())
    try Data("[0,1]".utf8).write(to: file)
    expect(try ChatMemoryEstimate.defaultMLX(model)).to(throwError())
    try JSONEncoder().encode(Array(0..<64)).write(to: file)
    let narrow = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    let resident: Int64 = 40_000 + 64 * 8 + 16 + 12 + 512
    expect(narrow.modelBytes) == resident
    expect(narrow.allocatorPaddingBytes) == 25_536
    expect(narrow.kvBits) == 16
    let projection = IndexedWeight(name: "layers.1.attn.wkv.weight", dtype: "F32", size: 4_096)
    try writeIndexedWeights(weights + [projection], in: root)
    let wide = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    expect(wide.kvBits) == 32
    expect(wide.cacheBytes) == (try estimate(fixture, length: nil)).cacheBytes
  }

  private var visionMetadata: Data {
    let vision = """
      "image_token_id":63,
      "vision_config":{"hidden_size":8,"num_attention_heads":2,"num_hidden_layers":1,
       "intermediate_size":6,"patch_size":2,"downsample_ratio":2,"max_image_tokens":12}
      """
    return Data((fixture.dropLast() + "," + vision + "}").utf8)
  }

  func testRegisteredTextModelsUseCheckpointLimits() async throws {
    await LMDModelTypes.register()
    for family in ["deepseek_v41", "deepseek_v41_text"] {
      let metadata = fixture.replacingOccurrences(of: "deepseek_v41", with: family)
      let model = try await LLMTypeRegistry.shared.createModel(
        configuration: Data(metadata.utf8), modelType: family)
      let language = try XCTUnwrap(model as? DeepseekV41Model)
      expect(language.maxPositionEmbeddings) == 512
      expect(language.vocabularySize) == 64
    }
  }

  func testRegisteredVisionModelUsesCheckpointForProcessorSettings() async throws {
    await LMDModelTypes.register()
    let metadata = visionMetadata
    let family = "deepseek_v41"
    let model = try await VLMTypeRegistry.shared.createModel(
      configuration: metadata, modelType: family)
    let provider = try XCTUnwrap(type(of: model) as? any VLMProcessorMetadataProviding.Type)
    let context = VLMProcessorLoadingContext(
      modelId: "tiny", modelType: family, configurationData: metadata)
    let processor = try provider.processorConfiguration(
      in: FileManager.default.temporaryDirectory, context: context)
    expect(processor.processorType) == "DeepseekV41VisionProcessor"
    expect(processor.data) == metadata
  }

  func testVisionEstimateRequiresCompleteWeightsAndMatchingImageToken() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let metadata = visionMetadata
    try metadata.write(to: root.appendingPathComponent("config.json"))
    try JSONEncoder().encode(Array(0..<64)).write(
      to: root.appendingPathComponent("engram_token_map.json"))
    let image = ModelDescriptor(
      id: "tiny", displayName: "tiny", path: root.path, capabilities: .init(vision: true))
    let text = ModelDescriptor(id: image.id, displayName: image.displayName, path: root.path)
    let weights = reducedVisionWeights()
    try writeIndexedWeights(weights, in: root)
    expect(try ChatMemoryEstimate.defaultMLX(image)).to(throwError())

    let tokenizer = root.appendingPathComponent("tokenizer.json")
    let marker = "<｜deepseek_image｜>"
    let matching = Data(#"{"added_tokens":[{"id":63,"content":"\#(marker)","special":true}]}"#.utf8)
    try matching.write(to: tokenizer)
    let visual = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(image))
    let ordinary = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(text))
    expect(visual.modelBytes) > ordinary.modelBytes
    expect(visual.prefillBytes) > ordinary.prefillBytes
    expect(visual.cacheBytes) == ordinary.cacheBytes
    expect(
      ModelCatalog.inferModelCapabilities(modelDir: root.path, kind: .chat, fileManager: .default))
      == ModelCapabilities(vision: true)

    try writeIndexedWeights(Array(weights.dropLast()), in: root)
    expect(try ChatMemoryEstimate.defaultMLX(image)).to(throwError())
    expect(
      ModelCatalog.inferModelCapabilities(
        modelDir: root.path, kind: .chat, fileManager: .default)) == .textOnly
  }

  private func reducedVisionWeights() -> [IndexedWeight] {
    let shapes: [String: [Int]] = [
      "language_model.embed.weight": [64, 32],
      "language_model.head.weight": [64, 32],
      "vision.patch_embed.proj.weight": [8, 12],
      "vision.patch_embed.proj.bias": [8],
      "vision.blocks.0.norm1.weight": [8],
      "vision.blocks.0.attn.wqkv.weight": [24, 8],
      "vision.blocks.0.attn.wqkv.bias": [24],
      "vision.blocks.0.attn.wo.weight": [8, 8],
      "vision.blocks.0.attn.wo.bias": [8],
      "vision.blocks.0.norm2.weight": [8],
      "vision.blocks.0.ffn.w1.weight": [12, 8],
      "vision.blocks.0.ffn.w2.weight": [8, 6],
      "vision.norm.weight": [8],
      "aligner.w1.weight": [32, 32],
      "aligner.w1.bias": [32],
      "aligner.w2.weight": [32, 32],
      "aligner.w2.bias": [32],
      "image_start": [32],
      "image_newline": [32],
    ]
    let floatBytes = MemoryLayout<Float>.stride
    let weight = IndexedWeight(name: "image_end", dtype: "F32", size: 32 * floatBytes, shape: [32])
    return shapes.map { name, shape in
      IndexedWeight(name: name, dtype: "F32", size: shape.reduce(floatBytes, *), shape: shape)
    } + [weight]
  }
}
