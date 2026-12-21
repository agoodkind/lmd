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

  private var released: String {
    let period = #""linear_attention","linear_attention","linear_attention","full_attention""#
    let schedule = Array(repeating: period, count: 12).joined(separator: ",")
    return """
      {"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text",
       "hidden_size":2560,"num_hidden_layers":48,"num_attention_heads":24,
       "dtype":"bfloat16","vocab_size":248320,"num_key_value_heads":2,"head_dim":256,
       "max_position_embeddings":262144,"num_experts":512,"num_experts_per_tok":10,
       "moe_intermediate_size":640,"shared_expert_intermediate_size":640,
       "layer_types":[\(schedule)],"linear_num_value_heads":48,"linear_num_key_heads":16,
       "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
       "indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,
       "indexer_budget":2048,"indexer_compress_ratio":4,"hc_count":4,"hc_lowrank":320,
       "output_gate_type":"sigmoid","ple_layer_ids":[2],"ple_embed_dim":2560,
       "ple_conv_kernel_size":4,"ngram_size":3,"ngram_vocab_size_base":20000000,
       "heads_per_ngram":8,"rms_norm_eps":1e-6,"eos_token_id":248044,
       "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}}
      """
  }

  func testFlashNextDFlash2ReservesRolledBackPoolsAndRecurrentHistory() throws {
    let draft = """
      {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16",
       "hidden_size":2560,"vocab_size":248320,"num_target_layers":48,"is_causal":false,
       "num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
       "intermediate_size":7680,"max_position_embeddings":262144,"rms_norm_eps":1e-6,
       "rope_parameters":{"rope_type":"default","rope_theta":10000},
       "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                      "sliding_attention","sliding_attention"],
       "use_sliding_window":true,"sliding_window":2048,"dflash_config":{"mask_token_id":248077,
       "target_layer_ids":[5,15,25,35,45],"block_size":8,"conv_group_size":16,
       "conv_kernel_size":2,"selector_rank":256,"selector_top_k":16}}
      """
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    try Data(released.utf8).write(to: directory.appendingPathComponent("config.json"))
    let target = ModelDescriptor(id: "custom", displayName: "custom", path: directory.path)
    expect(try ChatMemoryEstimate.defaultDFlash2Draft(for: target))
      == "incoai/Qwen3.8-Flash-Next-DFlash2"
    func estimate(
      _ draft: String,
      model: String? = nil,
      options: ChatLoadOptions = .init(draftModel: "/draft", speculation: .dflash2)
    ) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: Data((model ?? released).utf8),
        modelBytes: 4_096,
        contextLength: 4_096,
        options: options,
        draftBytes: 2_048,
        draftMetadata: Data(draft.utf8))
    }
    let result = try estimate(draft)
    let delta: Int64 = 48 * 128 * 128 * 4
    let convolution: Int64 = (2 * 16 + 48) * 128 * 3 * 2
    let history: Int64 = 3 * 3 * 2_560 * 4 * 2 + 2 * 4
    let fixed = 36 * (delta + convolution) + history
    let raw: Int64 = (4_096 + 255) * (2 * 2 * 256 + 128) * 2
    let pooled: Int64 = (1_024 + 255) * 128 * 2
    expect(result.cacheBytes) == fixed + 12 * (raw + pooled)
    expect(result.draftCacheBytes) == 2_048 * 5 * 2 * 8 * 128 * 2
    expect(result.decodeBytes) > fixed
    expect(result.prefillBytes) >= 4_096 * 5 * 2_560 * 2
    for (key, bad) in [("248077", "248070"), ("10000", "10000000"), ("[5,15", "[4,14")] {
      expect(try estimate(draft.replacingOccurrences(of: key, with: bad))).to(throwError())
    }
    expect(try estimate(draft, model: self.model)).to(throwError())
    expect(try estimate(draft, options: .init(speculation: .dflash2, parallel: 2))).to(throwError())
    expect(try estimate(draft, options: .init(speculation: .dflash2, preemption: true))).to(
      throwError())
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

  func testReducedFlashNextDFlash2RequiresAnExplicitNativeTextDraft() throws {
    let metadata =
      model
      .replacingOccurrences(of: #""hc_count":2"#, with: #""hc_count":4"#)
      .replacingOccurrences(
        of: #""model_type":"qwen4_exp_text""#,
        with: #""model_type":"qwen4_exp_text","max_position_embeddings":128"#)
    let draft = """
      {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","num_target_layers":2,
       "num_hidden_layers":1,"layer_types":["sliding_attention"],"vocab_size":64,
       "hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,
       "head_dim":8,"max_position_embeddings":128,"dtype":"bfloat16",
       "is_causal":false,"sliding_window":4,"use_sliding_window":true,
       "rope_parameters":{"rope_type":"default","rope_theta":10000},"rms_norm_eps":1e-6,
       "dflash_config":{"block_size":4,"mask_token_id":31,"target_layer_ids":[1,0],
        "conv_kernel_size":2,"conv_group_size":4,"selector_rank":8,"selector_top_k":4}}
      """
    func estimate(_ options: ChatLoadOptions, proposal: String? = nil) throws -> ChatMemoryEstimate
    {
      try ChatMemoryEstimate.estimate(
        metadata: Data(metadata.utf8),
        modelBytes: 1_000_000,
        contextLength: 32,
        options: options,
        draftBytes: 100_000,
        draftMetadata: Data((proposal ?? draft).utf8))
    }
    let explicit = ChatLoadOptions(languageOnly: true, draftModel: "local", speculation: .dflash2)
    expect(try estimate(explicit).draftCacheBytes) == 128
    expect(try estimate(.init(languageOnly: true, speculation: .dflash2))).to(throwError())
    expect(try estimate(.init(draftModel: "local", speculation: .dflash2))).to(throwError())
    let wrongTaps = draft.replacingOccurrences(of: "[1,0]", with: "[2,0]")
    expect(try estimate(explicit, proposal: wrongTaps)).to(throwError())
    try validateReducedExplicitDraft(target: metadata, draft: draft)
  }

  private func validateReducedExplicitDraft(target: String, draft: String) throws {
    let targetDirectory = try directory()
    let draftDirectory = try directory()
    try Data(target.utf8).write(to: targetDirectory.appendingPathComponent("config.json"))
    try Data(draft.utf8).write(to: draftDirectory.appendingPathComponent("config.json"))
    let mask = #"{"added_tokens":[{"id":31,"content":"<|mask|>","special":true}]}"#
    let tokenizer = targetDirectory.appendingPathComponent("tokenizer.json")
    try Data(mask.utf8).write(to: tokenizer)
    let header = """
      {"fc.weight":{"dtype":"BF16","shape":[16,32],"data_offsets":[0,1024]},
       "hidden_norm.weight":{"dtype":"BF16","shape":[16],"data_offsets":[1024,1056]},
       "norm.weight":{"dtype":"BF16","shape":[16],"data_offsets":[1056,1088]},
       "candidate_selector.hidden_projection.weight":{
         "dtype":"BF16","shape":[8,16],"data_offsets":[1088,1344]},
       "candidate_selector.predecessor_codebook":{
         "dtype":"BF16","shape":[64,8],"data_offsets":[1344,2368]},
       "candidate_selector.successor_codebook":{
         "dtype":"BF16","shape":[64,8],"data_offsets":[2368,3392]}}
      """
    let fields = Data(header.utf8)
    let prefix = withUnsafeBytes(of: UInt64(fields.count).littleEndian) { Data($0) }
    try (prefix + fields + Data(count: 3_392)).write(
      to: draftDirectory.appendingPathComponent("weights.safetensors"))
    let selected = ModelDescriptor(id: "target", displayName: "Target", path: targetDirectory.path)
    let proposal = ModelDescriptor(id: "draft", displayName: "Draft", path: draftDirectory.path)
    try ModelCatalog.validateExplicitNativeDFlash2(proposal, for: selected)
    let wrongMask = mask.replacingOccurrences(of: "31", with: "30")
    try Data(wrongMask.utf8).write(to: tokenizer)
    expect(try ModelCatalog.validateExplicitNativeDFlash2(proposal, for: selected)).to(throwError())
  }
}
