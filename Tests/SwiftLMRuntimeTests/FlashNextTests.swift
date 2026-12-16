//
//  FlashNextTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class FlashNextTests: XCTestCase {
  private let model = """
    {
      "model_type":"qwen4_exp","architectures":["Qwen4ExpForConditionalGeneration"],
      "language_model_only":false,"image_token_id":60,"video_token_id":61,
      "vision_start_token_id":62,"vision_end_token_id":63,
      "text_config":{
        "model_type":"qwen4_exp_text","hidden_size":16,"num_hidden_layers":2,
        "layer_types":["linear_attention","full_attention"],"vocab_size":64,
        "eos_token_id":0,"rms_norm_eps":1e-6,"tie_word_embeddings":false,"dtype":"bfloat16",
        "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.75,
          "mrope_section":[1,1,1],"mrope_interleaved":true},
        "head_dim":8,"num_attention_heads":2,"num_key_value_heads":1,
        "indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":8,
        "indexer_budget":2,"indexer_compress_ratio":2,
        "linear_num_key_heads":1,"linear_num_value_heads":2,
        "linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":3,
        "output_gate_type":"sigmoid","hidden_act":"silu","hc_count":2,"hc_lowrank":4,
        "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,
        "shared_expert_intermediate_size":8,"ple_layer_ids":[1],
        "ple_embed_dim":8,"ple_conv_kernel_size":2,"ngram_size":3,
        "ngram_vocab_size_base":11,"heads_per_ngram":1
      },
      "vision_config":{
        "model_type":"qwen4_exp","depth":1,"hidden_size":16,"intermediate_size":32,
        "out_hidden_size":16,"num_heads":2,"patch_size":2,"spatial_merge_size":2,
        "temporal_patch_size":2,"num_position_embeddings":16,"deepstack_visual_indexes":[],
        "hidden_act":"gelu_pytorch_tanh","in_channels":3
      }
    }
    """

  private let processor = """
    {"processor_class":"Qwen3VLProcessor","image_processor_type":"Qwen2VLImageProcessorFast",
     "patch_size":2,"merge_size":2,"temporal_patch_size":2,
     "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
     "size":{"longest_edge":16777216,"shortest_edge":65536}}
    """

  private func directory() throws -> URL {
    let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: path, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: path) }
    return path
  }

  func testCatalogRequiresMatchingProcessorAndAllFourSpecialTokens() throws {
    let path = try directory()
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(modelDir: path.path, kind: .chat, fileManager: .default)
    }
    let settings = path.appendingPathComponent("preprocessor_config.json")
    let tokens = path.appendingPathComponent("tokenizer.json")
    let delimiters = """
      {"added_tokens_decoder":{"62":{"content":"<|vision_start|>"},
        "63":{"content":"<|vision_end|>"}}}
      """
    let pads = """
      {"added_tokens":[{"id":60,"content":"<|image_pad|>","special":true},
        {"id":61,"content":"<|video_pad|>","special":true}]}
      """
    try Data(model.utf8).write(to: path.appendingPathComponent("config.json"))
    try Data(processor.utf8).write(to: settings)
    try Data(delimiters.utf8).write(to: path.appendingPathComponent("tokenizer_config.json"))
    expect(capabilities()) == .textOnly
    try Data(pads.utf8).write(to: tokens)
    expect(capabilities()) == ModelCapabilities(vision: true, video: true, videoSamplingFPS: 2)
    for invalid in [
      pads.replacingOccurrences(of: "61", with: "62"),
      pads.replacingOccurrences(of: "true", with: "false"),
      pads.replacingOccurrences(of: "[{", with: #"[{"id":62,"content":"other"},{"#),
    ] {
      try Data(invalid.utf8).write(to: tokens)
      expect(capabilities()) == .textOnly
    }
    try Data(pads.utf8).write(to: tokens)
    try FileManager.default.moveItem(
      at: settings, to: path.appendingPathComponent("processor_config.json"))
    expect(capabilities()) == .textOnly
    let wrong = processor.replacingOccurrences(of: #""patch_size":2"#, with: #""patch_size":4"#)
    try Data(wrong.utf8).write(to: settings)
    expect(capabilities()) == .textOnly
  }

  func testTextPoolsBlocksAndVisionRetainsRotaryPositions() throws {
    let path = try directory()
    let descriptor = ModelDescriptor(
      id: "test",
      displayName: "Flash-Next",
      path: path.path,
      sizeBytes: 100,
      capabilities: ModelCapabilities(vision: true, video: true))
    let metadata = Data(model.utf8)
    func estimate(_ tokens: Int, vision: Bool = false, slots: Int = 1) throws -> ChatMemoryEstimate
    {
      let config = ModelLoadConfig(
        contextLength: tokens, chat: .init(languageOnly: !vision, parallel: slots))
      return try ChatMemoryEstimate.estimateMLX(
        model: descriptor, config: config, metadata: metadata, draftMetadata: nil)
    }
    // One recurrent layer retains the convolution, FP32 matrix, PLE history and two token IDs.
    let fixed: Int64 = 128 + 512 + 192 + 8
    let raw: Int64 = 256 * (32 + 16)
    let pooled: Int64 = 256 * 16
    let angles: Int64 = 256 * 2 * 6 * 2
    expect(try estimate(2).cacheBytes) == fixed + raw
    let text = try estimate(3)
    expect(text.cacheBytes) == fixed + raw + pooled
    expect(try estimate(514).cacheBytes) == fixed + 3 * raw + 2 * pooled
    let vision = try estimate(3, vision: true)
    expect(vision.cacheBytes) == fixed + raw + angles
    expect(vision.prefillBytes) > text.prefillBytes
    expect(vision.promptSnapshotBytes) == nil
    let pair = try estimate(3, vision: true, slots: 2)
    expect(pair.totalBytes) == vision.totalBytes * 2 - vision.modelBytes
  }

  func testRejectsIncompatibleNestedModelsAndCacheFormats() throws {
    let metadata = Data(model.utf8)
    func estimate(_ data: Data, options: ChatLoadOptions? = nil) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: data, modelBytes: 100, contextLength: 64, options: options)
    }
    for invalid in [
      model.replacingOccurrences(of: "qwen4_exp_text", with: "qwen4_moe_text"),
      model.replacingOccurrences(of: "full_attention", with: "indexed_attention"),
      model.replacingOccurrences(of: "indexer_kv_heads\":1", with: "indexer_kv_heads\":2"),
    ] {
      expect(try estimate(Data(invalid.utf8))).to(throwError())
    }
    let incompatible: [ChatLoadOptions] = [
      .init(languageOnly: true, kvBits: .four), .init(languageOnly: true, kvFormat: .int8),
      .init(languageOnly: true, stateFormat: .bf16),
    ]
    for options in incompatible {
      expect(try estimate(metadata, options: options)).to(throwError())
    }
  }
}
