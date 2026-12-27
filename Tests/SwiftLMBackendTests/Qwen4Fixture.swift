//
//  Qwen4Fixture.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-26.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXVLM

/// A two-layer Qwen4 vision model with random weights and a tokenizer that marks turns.
enum Qwen4Fixture {
  private static let seed: UInt64 = 19
  private static let turnMarker = 7
  /// Each token decodes to one printable character.
  private static let firstScalar = 0x4E00

  static let metadata = """
    {"model_type":"qwen4_moe","image_token_id":60,"video_token_id":61,
     "vision_start_token_id":62,"vision_end_token_id":63,
     "vision_config":{"model_type":"qwen4_moe","hidden_size":16,"depth":1,
       "num_heads":2,"intermediate_size":32,"out_hidden_size":32,"num_position_embeddings":4,
       "patch_size":2,"temporal_patch_size":2,"spatial_merge_size":2},
     "text_config":{"model_type":"qwen4_moe_text","hidden_size":32,"num_hidden_layers":2,
       "layer_types":["linear_attention","full_attention"],"vocab_size":64,
       "eos_token_id":0,"rms_norm_eps":1e-6,"tie_word_embeddings":false,
       "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.75,"mrope_section":[1,1,1]},
       "head_dim":8,"num_attention_heads":4,"num_key_value_heads":1,
       "indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":8,
       "indexer_budget":2,"indexer_compress_ratio":2,
       "linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":8,
       "linear_value_head_dim":8,"linear_conv_kernel_dim":3,"output_gate_type":"sigmoid",
       "hc_count":2,"hc_lowrank":4,"num_experts":4,"num_experts_per_tok":2,
       "moe_intermediate_size":32,"shared_expert_intermediate_size":32,"ple_layer_ids":[],
       "ple_embed_dim":8,"ple_conv_kernel_size":2,"ngram_size":3,
       "ngram_vocab_size_base":11,"heads_per_ngram":1}}
    """

  private static let processor = Data(
    """
    {"processor_class":"Qwen4VLProcessor","image_processor_type":"Qwen2VLImageProcessorFast",
     "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
     "patch_size":2,"merge_size":2,"temporal_patch_size":2,"min_pixels":16,"max_pixels":16}
    """.utf8)

  static let expertShard = "model-experts.safetensors"

  static func writeCheckpoint(to directory: URL) async throws {
    let model = try await withRandomState(MLXRandom.RandomState(seed: seed)) {
      try await VLMTypeRegistry.shared.createModel(
        configuration: Data(metadata.utf8), modelType: "qwen4_moe")
    }
    var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    let patch = "vision_tower.patch_embed.proj.weight"
    guard let projection = weights[patch] else {
      throw VLMError.processing("The Qwen4 fixture lacks the image projection.")
    }
    // Converted Qwen4 checkpoints flatten image patches with channels first.
    weights[patch] = projection.movedAxis(source: -1, destination: 1).reshaped(
      projection.dim(0), -1)
    try Data(metadata.utf8).write(to: directory.appending(component: "config.json"))
    try processor.write(to: directory.appending(component: "preprocessor_config.json"))
    let experts = weights.filter { $0.key.contains(".mlp.switch_mlp.") }
    for key in experts.keys { weights.removeValue(forKey: key) }
    try MLX.save(arrays: experts, url: directory.appending(component: expertShard))
    try MLX.save(arrays: weights, url: directory.appending(component: "model.safetensors"))
  }

  static func container(writesToolCalls: Bool = false) async throws -> ModelContainer {
    let config = metadata.replacingOccurrences(
      of: #""ple_layer_ids":[]"#, with: #""ple_layer_ids":[1]"#)
    let model = try await withRandomState(MLXRandom.RandomState(seed: seed)) {
      try await VLMTypeRegistry.shared.createModel(
        configuration: Data(config.utf8), modelType: "qwen4_moe")
    }
    let settings = try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: processor)
    let tokenizer = TurnTokens(writesToolCalls: writesToolCalls)
    return ModelContainer(
      context: ModelContext(
        configuration: ModelConfiguration(
          directory: URL(fileURLWithPath: #filePath).deletingLastPathComponent()),
        model: model,
        processor: Qwen3VLProcessor(settings, tokenizer: tokenizer),
        tokenizer: tokenizer))
  }

  struct TurnTokens: MLXLMCommon.Tokenizer, TokenizerLoader {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    let writesToolCalls: Bool

    private static let firstMediaToken = 60
    private static let media = [
      "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>",
    ]

    func load(from _: URL) -> any MLXLMCommon.Tokenizer { self }
    func convertTokenToId(_ token: String) -> Int? {
      if token == "<|im_start|>" { return turnMarker }
      return Self.media.firstIndex(of: token).map { Self.firstMediaToken + $0 }
    }
    func convertIdToToken(_: Int) -> String? { nil }
    func encode(text _: String, addSpecialTokens _: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens _: Bool) -> String {
      if writesToolCalls {
        let call = #"<tool_call>{"name":"read","arguments":{}}</tool_call>"#
        return String(repeating: call, count: tokenIds.count)
      }
      return String(tokenIds.compactMap { Unicode.Scalar(firstScalar + $0).map(Character.init) })
    }
    func applyChatTemplate(
      messages _: [MLXLMCommon.Message],
      tools _: [MLXLMCommon.ToolSpec]?,
      additionalContext _: MLXLMCommon.Message?
    ) -> [Int] { [] }
  }
}
