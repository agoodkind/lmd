//
//  DFlashMemoryTests+MoE.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore

@testable import SwiftLMRuntime

enum ReducedDFlashFixture {
  static let target = """
    {"model_type":"qwen3_8_text","dtype":"bfloat16","hidden_size":16,"vocab_size":1024,
     "num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
     "max_position_embeddings":512,"intermediate_size":32,"full_attention_interval":4,
     "linear_num_value_heads":1,"linear_num_key_heads":1,"linear_conv_kernel_dim":2,
     "linear_value_head_dim":4,"linear_key_head_dim":4}
    """

  static let draft = """
    {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16",
     "hidden_size":16,"vocab_size":1024,"num_target_layers":4,"is_causal":false,
     "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
     "max_position_embeddings":512,"intermediate_size":32,"rms_norm_eps":1e-6,
     "rope_parameters":{"rope_type":"default","rope_theta":10000000},
     "layer_types":["sliding_attention","sliding_attention"],"use_sliding_window":true,
     "sliding_window":8,"dflash_config":{"mask_token_id":1000,"target_layer_ids":[1,3],
     "block_size":4,"conv_group_size":4,"conv_kernel_size":2,"selector_rank":4,"selector_top_k":2}}
    """
}

// MARK: - DFlashMemoryTests

extension DFlashMemoryTests {
  func testDeclaredOrnithSidecarRequiresAnExplicitNativeMoETargetOfWidth3072() throws {
    let target = ReducedDFlashFixture.target.replacingOccurrences(
      of: #""model_type":"qwen3_8_text""#,
      with: #""model_type":"qwen3_5_moe","num_experts":4,"num_experts_per_tok":2,"#
        + #""moe_intermediate_size":16,"shared_expert_intermediate_size":16"#)
    let draft = ReducedDFlashFixture.draft.replacingOccurrences(
      of: #""mask_token_id":1000"#, with: #""mask_token_id":1000,"mask_source":"sidecar""#)
    let modelBytes: Int64 = 1_000_000
    let draftBytes: Int64 = 100_000
    let contextLength = 32
    func estimate(width: Int, options: ChatLoadOptions) throws -> ChatMemoryEstimate {
      let dimensions = #""hidden_size":16"#
      let resized = "\"hidden_size\":\(width)"
      return try ChatMemoryEstimate.estimate(
        metadata: Data(target.replacingOccurrences(of: dimensions, with: resized).utf8),
        modelBytes: modelBytes,
        contextLength: contextLength,
        options: options,
        draftBytes: draftBytes,
        draftMetadata: Data(draft.replacingOccurrences(of: dimensions, with: resized).utf8))
    }
    let explicit = ChatLoadOptions(languageOnly: true, draftModel: "/draft", speculation: .dflash2)
    let implicit = ChatLoadOptions(languageOnly: true, speculation: .dflash2)
    let ornithWidth = 3_072
    let incompatibleWidth = 16
    expect(try estimate(width: ornithWidth, options: explicit).draftCacheBytes) > 0
    expect(try estimate(width: incompatibleWidth, options: explicit)).to(throwError())
    expect(try estimate(width: ornithWidth, options: implicit)).to(throwError())
  }

  func testReducedMoEDFlash2RequiresAnExplicitNativeTextDraft() throws {
    let target = ReducedDFlashFixture.target.replacingOccurrences(
      of: #""model_type":"qwen3_8_text""#,
      with: #""model_type":"qwen3_5_moe","num_experts":4,"num_experts_per_tok":2,"#
        + #""moe_intermediate_size":16,"shared_expert_intermediate_size":16"#)
    let targetBytes: Int64 = 1_000_000
    let sequenceLength = 32
    let draftBytes: Int64 = 100_000
    let fixture = ReducedDFlashFixture.draft
    func estimate(_ options: ChatLoadOptions, draft: String? = nil) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: Data(target.utf8),
        modelBytes: targetBytes,
        contextLength: sequenceLength,
        options: options,
        draftBytes: draftBytes,
        draftMetadata: Data((draft ?? fixture).utf8))
    }
    let explicit = ChatLoadOptions(languageOnly: true, draftModel: "/draft", speculation: .dflash2)
    expect(try estimate(explicit).draftCacheBytes) > 0
    expect(try estimate(.init(languageOnly: true, speculation: .dflash2))).to(throwError())
    expect(try estimate(.init(draftModel: "/draft", speculation: .dflash2))).to(throwError())
    for (before, after) in [
      (#""hidden_size":16"#, #""hidden_size":32"#),
      (#""vocab_size":1024"#, #""vocab_size":1025"#),
      ("[1,3]", "[1,4]"),
      ("[1,3]", "[1,1]"),
    ] {
      expect(try estimate(explicit, draft: fixture.replacingOccurrences(of: before, with: after)))
        .to(throwError())
    }
  }

  static func invalidMoETargets(_ target: String, flat: String) -> [String] {
    [
      flat, target.replacingOccurrences(of: "262144", with: "128"),
      target.replacingOccurrences(of: "10000000", with: "1000000"),
      target.replacingOccurrences(of: "experts_per_tok\":8", with: "experts_per_tok\":4"),
      target.replacingOccurrences(of: #""qwen3_5_moe""#, with: #""qwen3_8_moe""#),
    ]
  }

  static func moePair(ornith: Bool, nested: Bool = true) -> (String, String) {
    let width = ornith ? "3072" : "2048"
    let layers = ornith ? "48" : "40"
    let heads = ornith ? "32" : "16"
    let inner = ornith ? "1024" : "512"
    let values = ornith ? "64" : "32"
    let projection = ornith ? "9216" : "6144"
    let block = ornith ? "16" : "8"
    let captures = ornith ? "[1,7,14,20,26,32,39,45]" : "[1,6,11,16,22,27,32,37]"
    let text = """
      {"model_type":"qwen3_5_moe_text",
       "hidden_size":\(width),"num_hidden_layers":\(layers),"num_attention_heads":\(heads),
       "dtype":"bfloat16","vocab_size":248320,"num_key_value_heads":2,"head_dim":256,
       "max_position_embeddings":262144,"num_experts":256,"num_experts_per_tok":8,
       "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25},
       "moe_intermediate_size":\(inner),"shared_expert_intermediate_size":\(inner),
       "full_attention_interval":4,"linear_num_value_heads":\(values),"linear_num_key_heads":16,
       "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4}
      """
    let draft = """
      {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16",
       "hidden_size":\(width),"vocab_size":248320,"num_target_layers":\(layers),"is_causal":false,
       "num_hidden_layers":6,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
       "intermediate_size":\(projection),"max_position_embeddings":262144,"rms_norm_eps":1e-6,
       "rope_parameters":{"rope_type":"default","rope_theta":10000000},
       "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                      "sliding_attention","sliding_attention","sliding_attention"],
       "use_sliding_window":true,"sliding_window":2048,"dflash_config":{"mask_token_id":248077,
       "target_layer_ids":\(captures),"block_size":\(block),"conv_group_size":16,
       "conv_kernel_size":2,"selector_rank":256,"selector_top_k":16}}
      """
    let target = nested ? #"{"model_type":"qwen3_5_moe","text_config":"# + text + "}" : text
    return (target, draft)
  }
}
