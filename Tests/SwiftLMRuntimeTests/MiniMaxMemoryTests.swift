//
//  MiniMaxMemoryTests.swift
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

final class MiniMaxMemoryTests: XCTestCase {
  private let textConfig = """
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
     "dtype":"bfloat16","vision_config":{},"text_config":\(textConfig)}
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
    let prefix = #"{"model_type":"minimax_m3","torch_dtype":"bfloat16","#
    let flat = prefix + String(textConfig.dropFirst())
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

  private let visionMetadata = """
    {
      "model_type":"minimax_m3_vl","architectures":["MiniMaxM3SparseForConditionalGeneration"],
      "text_config":{
        "hidden_size":16,"num_hidden_layers":2,"vocab_size":32,"max_position_embeddings":512,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"rotary_dim":4,
        "rope_theta":10000,"rms_norm_eps":1e-6,"intermediate_size":32,
        "dense_intermediate_size":64,"shared_intermediate_size":32,"num_local_experts":4,
        "num_experts_per_tok":2,"n_shared_experts":1,"routed_scaling_factor":2,
        "moe_layer_freq":[0,1],"sparse_attention_config":{
          "sparse_index_dim":4,"sparse_num_index_heads":1,"sparse_block_size":4,
          "sparse_topk_blocks":2,"sparse_attention_freq":[0,1],"sparse_local_block":1}
      },
      "vision_config":{
        "model_type":"clip_vision_model","hidden_size":16,"num_attention_heads":2,
        "num_hidden_layers":1,"intermediate_size":32,"patch_size":2,"projection_dim":16,
        "position_embedding_type":"rope","rope_mode":"3d","rope_theta":10000,
        "hidden_act":"gelu","layer_norm_eps":0.00001,"num_channels":3,"vision_segment_max_frames":2
      },
      "img_token_compression_config":{"image_token_compression_method":"patch_merge",
          "spatial_merge_size":2,"temporal_patch_size":2},
      "image_token_index":25,"video_token_index":26,"multimodal_projector_bias":true,
      "process_image_mode":"dynamic_res","projector_hidden_act":"gelu","vision_feature_layer":-1,
      "vision_feature_select_strategy":"full","projector_hidden_size":16
    }
    """
  private let processor = """
    {
     "processor_class":"MiniMaxM3VLProcessor",
     "image_processor":{"image_processor_type":"MiniMaxM3VLImageProcessor",
       "patch_size":2,"merge_size":2,"temporal_patch_size":2,"min_pixels":16,"max_pixels":64,
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"do_resize":true,
       "do_normalize":true,"do_convert_rgb":true,"do_rescale":true,"rescale_factor":0.00392156862745098},
     "video_processor":{"video_processor_type":"MiniMaxM3VLVideoProcessor",
       "patch_size":2,"merge_size":2,"temporal_patch_size":2,"min_pixels":16,"max_pixels":64,
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"do_resize":true,
       "do_normalize":true,"do_convert_rgb":true,"do_rescale":true,"rescale_factor":0.00392156862745098,
       "max_frames":8,"fps":1,"do_sample_frames":false}
    }
    """
  private let markerJSON = """
    {"added_tokens":[{"id":25,"content":"]<]image[>[","special":true},
      {"id":26,"content":"]<]video[>[","special":true},
      {"id":29,"content":"]<]start of image[>[","special":true},
      {"id":30,"content":"]<]end of image[>[","special":true}]}
    """

  private func visionFixture() throws -> URL {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    try Data(visionMetadata.utf8).write(to: root.appendingPathComponent("config.json"))
    try Data(processor.utf8).write(to: root.appendingPathComponent("processor_config.json"))
    try Data(markerJSON.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
    try Data(#"{"image_processor_type":"MiniMaxM3VLImageProcessor"}"#.utf8).write(
      to: root.appendingPathComponent("preprocessor_config.json"))
    return root
  }
}

// MARK: - MiniMaxMemoryTests

extension MiniMaxMemoryTests {
  private func writeVisionShard(_ root: URL, omit: String? = nil, wrongShape: Bool = false) throws {
    struct Tensor: Encodable {
      let dtype = "BF16"
      let shape: [Int]
      let dataOffsets: [Int]
    }
    var tensors = [String: Tensor]()
    var bytes = 0
    func add(_ name: String, _ shape: [Int]) {
      guard name != omit else { return }
      let end = bytes + shape.reduce(2, *)
      tensors[name] = Tensor(shape: shape, dataOffsets: [bytes, end])
      bytes = end
    }
    addTextTensors(add)
    let vision = "vision_tower.vision_model."
    add(vision + "embeddings.patch_embedding.weight", wrongShape ? [16, 24] : [16, 3, 2, 2, 2])
    let layer = vision + "encoder.layers.0."
    for norm in [vision + "pre_layrnorm", layer + "layer_norm1", layer + "layer_norm2"] {
      add(norm + ".weight", [16])
      add(norm + ".bias", [16])
    }
    for key in ["q", "k", "v", "out"] {
      add(layer + "self_attn.\(key)_proj.weight", [16, 16])
      add(layer + "self_attn.\(key)_proj.bias", [16])
    }
    add(layer + "mlp.fc1.weight", [32, 16])
    add(layer + "mlp.fc1.bias", [32])
    add(layer + "mlp.fc2.weight", [16, 32])
    add(layer + "mlp.fc2.bias", [16])
    for prefix in ["multi_modal_projector", "patch_merge_mlp"] {
      add(prefix + ".linear_1.weight", [16, prefix == "patch_merge_mlp" ? 64 : 16])
      add(prefix + ".linear_1.bias", [16])
      add(prefix + ".linear_2.weight", [16, 16])
      add(prefix + ".linear_2.bias", [16])
    }
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    var header = try encoder.encode(tensors)
    while !header.count.isMultiple(of: 8) { header.append(32) }
    var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    file.append(header)
    file.append(Data(count: bytes))
    try file.write(to: root.appendingPathComponent("model.safetensors"))
  }

  private func addTextTensors(_ add: (String, [Int]) -> Void) {
    let text = "language_model.model."
    add(text + "embed_tokens.weight", [32, 16])
    add("language_model.lm_head.weight", [32, 16])
    add(text + "norm.weight", [16])
    for layer in 0...1 {
      let prefix = text + "layers.\(layer)."
      add(prefix + "input_layernorm.weight", [16])
      add(prefix + "post_attention_layernorm.weight", [16])
      for (projection, size) in [("q", 16), ("k", 8), ("v", 8), ("o", 16)] {
        add(prefix + "self_attn." + projection + "_proj.weight", [size, 16])
      }
      for key in ["q", "k"] {
        add(prefix + "self_attn." + key + "_norm.weight", [8])
        if layer == 1 {
          add(prefix + "self_attn.index_" + key + "_proj.weight", [4, 16])
          add(prefix + "self_attn.index_" + key + "_norm.weight", [4])
        }
      }
    }
    let mlp = text + "layers.0.mlp."
    add(mlp + "gate_proj.weight", [64, 16])
    add(mlp + "up_proj.weight", [64, 16])
    add(mlp + "down_proj.weight", [16, 64])
    let experts = text + "layers.1.block_sparse_moe."
    add(experts + "gate.weight", [4, 16])
    add(experts + "e_score_correction_bias", [4])
    add(experts + "switch_mlp.gate_up_proj.weight", [5, 64, 16])
    add(experts + "switch_mlp.down_proj.weight", [5, 16, 32])
  }

  func testRegisteredMiniMaxModelsAcceptTheCheckpointLayerShapes() async throws {
    await LMDModelTypes.register()
    let prefix = "language_model."
    var expected = [String: [Int]]()
    addTextTensors { name, shape in expected[name] = shape }

    let vision = try await VLMTypeRegistry.shared.createModel(
      configuration: Data(visionMetadata.utf8), modelType: "minimax_m3_vl")
    var visualText = [String: [Int]]()
    for (key, value) in vision.parameters().flattened() where key.hasPrefix(prefix) {
      visualText[key] = value.shape
    }
    expect(visualText) == expected

    let flat = #"{"model_type":"minimax_m3","# + String(textConfig.dropFirst())
    for (key, metadata) in [("minimax_m3", flat), ("minimax_m3_vl", visionMetadata)] {
      let text = try await LLMTypeRegistry.shared.createModel(
        configuration: Data(metadata.utf8), modelType: key)
      var textOnly = [String: [Int]]()
      for (name, value) in text.parameters().flattened() {
        textOnly[prefix + name] = value.shape
      }
      expect(textOnly) == expected
    }
  }

  func testMiniMaxRequiresCompleteVisionHeadersAndMarkers() throws {
    let root = try visionFixture()
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(modelDir: root.path, kind: .chat, fileManager: .default)
    }
    expect(capabilities()) == .textOnly
    for missing in [
      "multi_modal_projector.linear_1.bias", "patch_merge_mlp.linear_2.weight",
      "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.weight",
      "vision_tower.vision_model.pre_layrnorm.weight",
    ] {
      try writeVisionShard(root, omit: missing)
      expect(capabilities()) == .textOnly
    }
    try writeVisionShard(root, wrongShape: true)
    expect(capabilities()) == .textOnly
    try writeVisionShard(root)
    expect(capabilities().vision) == true
    expect(capabilities().video) == true
    expect(capabilities().videoSamplingFPS) == 1
    let changed = markerJSON.replacingOccurrences(of: "29", with: "30")
    try Data(changed.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
    expect(capabilities()) == .textOnly
    try Data(markerJSON.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
    let mismatch = processor.replacingOccurrences(of: "merge_size\":2", with: "merge_size\":1")
    try Data(mismatch.utf8).write(to: root.appendingPathComponent("processor_config.json"))
    expect(capabilities()) == .textOnly
  }

  func testMiniMaxReservesBothProjectorsAndTheLargestVideoSegment() throws {
    let root = try visionFixture()
    try writeVisionShard(root)
    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: root.path, kind: .chat, fileManager: .default)
    let model = ModelDescriptor(
      id: "test",
      displayName: "test",
      path: root.path,
      sizeBytes: 64_000,
      capabilities: capabilities)
    let metadata = Data(visionMetadata.utf8)
    func estimate(_ textOnly: Bool, _ slots: Int = 1) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimateMLX(
        model: model,
        config: .init(contextLength: 16, chat: .init(languageOnly: textOnly, parallel: slots)),
        metadata: metadata,
        draftMetadata: nil)
    }
    let text = try estimate(true)
    let image = try estimate(false)
    let video = try ChatMemoryEstimate.estimateMiniMaxVision(
      model: model, config: .init(contextLength: 16), metadata: metadata, video: true)
    // The patch projection, tower and two projectors contain 4,496 BF16 elements.
    expect(image.modelBytes - text.modelBytes) == 8_992
    expect(video.modelBytes) == image.modelBytes
    expect(image.cacheBytes) == text.cacheBytes
    expect(image.prefillBytes - text.prefillBytes) == 27_648
    expect(video.prefillBytes - text.prefillBytes) == 52_224
    expect(image.decodeBytes - text.decodeBytes) == 6_144
    let parallel = try estimate(false, 2)
    expect(parallel.totalBytes - image.modelBytes) == 2 * (image.totalBytes - image.modelBytes)
    let automatic = try XCTUnwrap(ChatMemoryEstimate.defaultIndexedVideo(model))
    expect(automatic.contextLength) == 512
    expect(automatic.prefillBytes) > video.prefillBytes
    try writeVisionShard(root, wrongShape: true)
    expect(try estimate(false)).to(throwError())
    expect(try estimate(true)) == text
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
