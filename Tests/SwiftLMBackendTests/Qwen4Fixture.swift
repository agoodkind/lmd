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

  static func container(writesToolCalls: Bool = false) async throws -> ModelContainer {
    let config = metadata.replacingOccurrences(
      of: #""ple_layer_ids":[]"#, with: #""ple_layer_ids":[1]"#)
    let model = try await withRandomState(MLXRandom.RandomState(seed: seed)) {
      try await VLMTypeRegistry.shared.createModel(
        configuration: Data(config.utf8), modelType: "qwen4_moe")
    }
    let settings = try JSONDecoder().decode(
      Qwen3VLProcessorConfiguration.self,
      from: Data(
        """
        {"image_processor_type":"Qwen2VLImageProcessorFast",
         "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
         "patch_size":2,"merge_size":2,"temporal_patch_size":2,"min_pixels":16,"max_pixels":16}
        """.utf8))
    let tokenizer = TurnTokens(writesToolCalls: writesToolCalls)
    return ModelContainer(
      context: ModelContext(
        configuration: ModelConfiguration(
          directory: URL(fileURLWithPath: #filePath).deletingLastPathComponent()),
        model: model,
        processor: Qwen3VLProcessor(settings, tokenizer: tokenizer),
        tokenizer: tokenizer))
  }

  private struct TurnTokens: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    let writesToolCalls: Bool

    func convertTokenToId(_ token: String) -> Int? { token == "<|im_start|>" ? turnMarker : nil }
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
