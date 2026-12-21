//
//  GLM5NextMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLXLLM
import MLXVLM
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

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
    let experts = (0..<4).map { index in
      let name = "model.layers.1.mlp.experts.\(index).up_proj.weight"
      return IndexedWeight(name: name, dtype: "U32", size: 10_000)
    }
    let weights =
      experts + [
        .init(name: "model.visual.norm.weight", dtype: "F32", size: 4),
        .init(name: "model.language_model.layers.2.eh_proj.weight", dtype: "F32", size: 4),
        .init(name: "model.language_model.layers.1.mlp.gate.weight", dtype: "U32", size: 64),
        .init(name: "model.language_model.layers.1.mlp.gate.scales", dtype: "BF16", size: 8),
        .init(name: "model.language_model.layers.1.mlp.gate.biases", dtype: "BF16", size: 8),
        .init(name: "model.layers.0.self_attn.A_log", dtype: "BF16", size: 4),
        .init(name: "model.layers.0.self_attn.o_norm.weight", dtype: "F32", size: 32),
        .init(name: "model.layers.0.hc_ffn_scale", dtype: "F32", size: 12),
      ]
    try writeIndexedWeights(weights, in: root)
    let result = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    let resident: Int64 = 40_000 + 4 * 32 * 4 + 2 * 4 + 32 + 12
    expect(result.modelBytes) == resident
    expect(result.allocatorPaddingBytes) == 25_536
    expect(result.kvBits) == 16
    let scales = "model.language_model.layers.1.self_attn.kv_a_proj_with_mqa.scales"
    let projection = IndexedWeight(name: scales, dtype: "F32", size: 64)
    try writeIndexedWeights(weights + [projection], in: root)
    let wide = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    expect(wide.kvBits) == 32
    expect(wide.cacheBytes) > result.cacheBytes
  }
}

// MARK: - GLM5NextMemoryTests

extension GLM5NextMemoryTests {
  private var visual: String {
    """
    {"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"],
     "image_token_id":54,"image_start_token_id":55,"image_end_token_id":56,
     "video_token_id":57,"video_start_token_id":58,"video_end_token_id":59,
     "vision_config":{"model_type":"glm5_next_vision","depth":1,"num_heads":1,
     "hidden_size":8,"intermediate_size":16,"out_hidden_size":32,"patch_size":2,
     "in_channels":3,"temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"silu",
     "swiglu_limit":10,"projection_intermediate_size":64,"attention_bias":true},
     "text_config":\(text)}
    """
  }

  private var settings: String {
    """
    "do_rescale":true,"do_resize":true,"do_convert_rgb":true,"do_normalize":true,"resample":3,
    "patch_expand_factor":1,"merge_size":2,"temporal_patch_size":2,"patch_size":2,
    "min_image_tokens":1,"rescale_factor":0.00392156862745098,
    "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]
    """
  }

  private var imageProcessor: String {
    """
    {"processor_class":"Glm5NextProcessor","image_processor_type":"Glm5NextImageProcessor",
     "max_image_tokens":8,\(settings)}
    """
  }

  private var videoProcessor: String {
    """
    {"video_processor_type":"Glm5NextVideoProcessor","do_sample_frames":true,"max_frames":16,
     "max_image_tokens":32,"fps":2,\(settings)}
    """
  }

  private var markers: String {
    """
    {"added_tokens":[{"id":54,"content":"<|image|>","special":false},
      {"id":55,"content":"<|begin_of_image|>","special":true},
      {"id":56,"content":"<|end_of_image|>","special":true},
      {"id":57,"content":"<|video|>","special":false},
      {"id":58,"content":"<|begin_of_video|>","special":true},
      {"id":59,"content":"<|end_of_video|>","special":true}]}
    """
  }

  func testRegisteredTextModelsAllocateBothLayerCaches() async throws {
    await LMDModelTypes.register()
    for (family, metadata) in [("glm5_next", wrapper), ("glm5_next_text", text)] {
      let model = try await LLMTypeRegistry.shared.createModel(
        configuration: Data(metadata.utf8), modelType: family)
      let caches = try model.newCache(parameters: nil)
      expect(caches.count) == 2
    }
  }

  func testRegisteredVisionModelUsesCheckpointLimits() async throws {
    await LMDModelTypes.register()
    let model = try await VLMTypeRegistry.shared.createModel(
      configuration: Data(visual.utf8), modelType: "glm5_next")
    let vision = try XCTUnwrap(model as? GLM5NextVision)
    expect(vision.maxPositionEmbeddings) == 512
    expect(vision.vocabularySize) == 64
  }

  private func visionDirectory() throws -> URL {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    try Data(visual.utf8).write(to: root.appendingPathComponent("config.json"))
    try Data(markers.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
    try Data(imageProcessor.utf8).write(to: root.appendingPathComponent("preprocessor_config.json"))
    return root
  }

  private func writeVisionWeights(_ root: URL, broken: Bool = false) throws {
    struct Tensor: Encodable {
      let dtype = "BF16"
      let shape: [Int]
      let dataOffsets: [Int]
    }
    var tensors: [String: Tensor] = [:]
    var size = 0
    func add(_ key: String, _ shape: [Int]) {
      let end = size + shape.reduce(2, *)
      tensors[key] = Tensor(shape: shape, dataOffsets: [size, end])
      size = end
    }
    add("model.language_model.embed_tokens.weight", [64, 32])
    add("lm_head.weight", [64, 32])
    let prefix = "model.visual."
    add(prefix + "patch_embed.proj.weight", [8, 3, 2, 2, 2])
    add(prefix + "patch_embed.proj.bias", [8])
    add(prefix + "downsample.weight", [32, 8, 2, 2])
    add(prefix + "downsample.bias", [32])
    add(prefix + "post_layernorm.weight", [8])
    add(prefix + "merger.proj.weight", [32, 32])
    add(prefix + "merger.post_projection_norm.weight", [32])
    add(prefix + "merger.post_projection_norm.bias", [32])
    add(prefix + "merger.gate_proj.weight", [64, 32])
    add(prefix + "merger.up_proj.weight", [64, 32])
    add(prefix + "merger.down_proj.weight", broken ? [64, 32] : [32, 64])
    let block = prefix + "blocks.0."
    for norm in ["norm1", "norm2", "attn.q_norm", "attn.k_norm"] {
      add(block + norm + ".weight", [8])
    }
    for (projection, rows, columns) in [
      ("attn.qkv", 24, 8), ("attn.proj", 8, 8), ("mlp.gate_proj", 16, 8),
      ("mlp.up_proj", 16, 8), ("mlp.down_proj", 8, 16),
    ] {
      add(block + projection + ".weight", [rows, columns])
      add(block + projection + ".bias", [rows])
    }
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    let header = try encoder.encode(tensors)
    var length = UInt64(header.count).littleEndian
    var data = withUnsafeBytes(of: &length) { Data($0) }
    data.append(header)
    data.append(Data(repeating: 0, count: size))
    try data.write(to: root.appendingPathComponent("model.safetensors"))
  }

  func testGLMCatalogRequiresTheTowerAndMarkersAndValidatesVideoSeparately() throws {
    let root = try visionDirectory()
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(modelDir: root.path, kind: .chat, fileManager: .default)
    }
    expect(capabilities()) == .textOnly
    try writeVisionWeights(root, broken: true)
    expect(capabilities()) == .textOnly
    try writeVisionWeights(root)
    expect(capabilities()) == ModelCapabilities(vision: true)
    let video = root.appendingPathComponent("video_preprocessor_config.json")
    try Data("{}".utf8).write(to: video)
    expect(capabilities()) == ModelCapabilities(vision: true)
    try Data(videoProcessor.utf8).write(to: video)
    expect(capabilities()) == ModelCapabilities(vision: true, video: true, videoSamplingFPS: 2)
    let invalid = markers.replacingOccurrences(of: "54", with: "55")
    try Data(invalid.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
    expect(capabilities()) == .textOnly
    try Data(markers.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
    let mismatch = imageProcessor.replacingOccurrences(of: "patch_size\":2", with: "patch_size\":3")
    try Data(mismatch.utf8).write(to: root.appendingPathComponent("preprocessor_config.json"))
    expect(capabilities()) == .textOnly
  }

  func testGLMReservesVisionOnceAndUsesTheSameNativeDecoder() throws {
    let root = try visionDirectory()
    try writeVisionWeights(root)
    let videoFile = root.appendingPathComponent("video_preprocessor_config.json")
    try Data(videoProcessor.utf8).write(to: videoFile)
    let model = ModelDescriptor(
      id: "tiny",
      displayName: "tiny",
      path: root.path,
      sizeBytes: 32_000,
      capabilities: ModelCapabilities(vision: true, video: true, videoSamplingFPS: 2))
    let data = Data(visual.utf8)
    func load(_ textOnly: Bool, slots: Int = 1) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimateMLX(
        model: model,
        config: .init(contextLength: 16, chat: .init(languageOnly: textOnly, parallel: slots)),
        metadata: data,
        draftMetadata: nil)
    }
    let plain = try load(true)
    let image = try load(false)
    let video = try ChatMemoryEstimate.estimateGLMVision(
      model: model, config: .init(contextLength: 16), metadata: data, video: true)
    expect(image.modelBytes - plain.modelBytes) == 18_480
    expect(image.cacheBytes) == plain.cacheBytes
    expect(video.modelBytes) == image.modelBytes
    expect(image.decodeBytes - plain.decodeBytes) == 6_144
    expect(image.prefillBytes - plain.prefillBytes) == 45_056
    expect(video.prefillBytes - plain.prefillBytes) == 81_920
    let parallel = try load(false, slots: 2)
    expect(parallel.totalBytes - image.modelBytes) == 2 * (image.totalBytes - image.modelBytes)
    let automatic = try XCTUnwrap(ChatMemoryEstimate.defaultIndexedVideo(model))
    expect(automatic.contextLength) == 512
    try writeVisionWeights(root, broken: true)
    expect(try load(false)).to(throwError())
    expect(try load(true)) == plain
  }
}
