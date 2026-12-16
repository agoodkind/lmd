//
//  DFlashMemoryTests+MoE.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation

extension DFlashMemoryTests {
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
