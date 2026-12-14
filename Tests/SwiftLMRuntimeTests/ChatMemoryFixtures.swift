//
//  ChatMemoryFixtures.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation

enum ChatMemoryFixtures {
  static let dense = Data(
    """
    {
      "model_type":"llama", "hidden_size":64, "num_hidden_layers":2, "num_attention_heads":2,
      "num_key_value_heads":1, "vocab_size":128, "intermediate_size":128, "torch_dtype":"float16",
      "quantization":{"bits":4}
    }
    """.utf8)
  static let hybrid = Data(
    """
    {
      "model_type":"qwen4_moe", "text_config":{
        "model_type":"qwen4_moe_text", "dtype":"bfloat16", "hidden_size":16, "vocab_size":64,
        "num_hidden_layers":2, "num_attention_heads":2, "num_key_value_heads":1, "head_dim":8,
        "layer_types":["linear_attention","full_attention"], "hc_count":2,
        "indexer_head_dim":8, "indexer_n_heads":2, "indexer_compress_ratio":2, "indexer_budget":2,
        "linear_num_value_heads":2, "linear_num_key_heads":1, "linear_conv_kernel_dim":3,
        "linear_value_head_dim":8, "linear_key_head_dim":8,
        "ple_layer_ids":[1], "ngram_size":3, "ple_conv_kernel_size":2
      }
    }
    """.utf8)
  static let draft = Data(
    """
    {
      "model_type":"qwen3", "architectures":["DFlash2DraftModel"], "dtype":"bfloat16",
      "hidden_size":16, "vocab_size":64, "num_hidden_layers":1, "num_attention_heads":2,
      "num_key_value_heads":1, "head_dim":8, "block_size":4, "sliding_window":8,
      "dflash_config":{"target_layer_ids":[0]}
    }
    """.utf8)
}
