//
//  GGUFQwenMetadata+Qwen4.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

extension GGUFQwenMetadata {
  private func sparseSchedule() throws -> ([Int], Int) {
    let minimumTensors = 10
    for key in ["nextn_predict_layers", "leading_dense_block_count"] {
      if let value = integer("qwen4exp.\(key)"), value != 0 {
        throw GGUFError("Unsupported qwen4exp.\(key). Use a text trunk without MTP.")
      }
    }
    if let scaling = metadata["qwen4exp.rope.scaling.type"] {
      guard case .text("none") = scaling else {
        throw GGUFError("Unsupported Qwen4 RoPE scaling.")
      }
    }
    guard !metadata.keys.contains(where: { $0.contains("hadamard") }) else {
      throw GGUFError(
        "Qwen4 Hadamard-folded weights require a different activation layout.")
    }
    let layers = try number("block_count")
    let ratios = try array("attention.compress_ratios")
    guard layers == ratios.count, layers <= tensorNames.count / minimumTensors,
      let ratio = ratios.first(where: { $0 > 1 }),
      ratios.allSatisfy({ $0 == 0 || $0 == ratio })
    else { throw GGUFError("Inconsistent Qwen4 sparse attention schedule.") }
    if metadata["qwen4exp.attention.recurrent_layers"] != nil {
      guard try array("attention.recurrent_layers") == ratios.map({ $0 == 0 ? 1 : 0 })
      else {
        throw GGUFError("Inconsistent Qwen4 recurrent layer schedule.")
      }
    }
    return (ratios, ratio)
  }

  public func qwen4Configuration(tokenizer: GGUFVocabulary) throws -> Data {
    let (ratios, ratio) = try sparseSchedule()
    let layers = ratios.count
    let sectionCount = 4
    let axisCount = 3
    let pairWidth = 2
    let hidden = try number("embedding_length")
    let head = try number("attention.key_length")
    let rotary = try number("rope.dimension_count")
    let sections = try array("rope.dimension_sections")
    let linearDim = try number("ssm.state_size")
    let values = try number("ssm.time_step_rank")
    let hc = try number("hyper_connection.count")
    guard try number("attention.value_length") == head,
      try number("ssm.inner_size") == values * linearDim,
      hc > 1, hc * hidden <= Int32.max,
      rotary <= head, sections.count == sectionCount,
      sections.allSatisfy({ (0...rotary).contains($0) }),
      sections.reduce(0, +) * pairWidth == rotary
    else {
      throw GGUFError("Inconsistent Qwen4 attention or rotary dimensions.")
    }
    let ple = try embeddingFields(hidden: hidden, eos: tokenizer.eos, layers: layers)
    var config: [String: any Sendable] = [
      "model_type": "qwen4_moe_text", "hidden_size": hidden, "num_hidden_layers": layers,
      "layer_types": ratios.map { $0 == 0 ? "linear_attention" : "full_attention" },
      "vocab_size": tokenizer.tokens.count, "eos_token_id": tokenizer.eos,
      "rms_norm_eps": try real("attention.layer_norm_rms_epsilon"),
      "tie_word_embeddings": !tensorNames.contains("output.weight"),
      "max_position_embeddings": try number("context_length"),
      "rope_parameters": [
        "rope_theta": try real("rope.freq_base"),
        "partial_rotary_factor": Float(rotary) / Float(head),
        "mrope_section": Array(sections.prefix(axisCount)),
      ] as [String: any Sendable],
      "head_dim": head, "num_attention_heads": try number("attention.head_count"),
      "num_key_value_heads": try number("attention.head_count_kv"),
      "indexer_n_heads": try number("attention.indexer.head_count"),
      "indexer_kv_heads": 1,
      "indexer_head_dim": try number("attention.indexer.key_length"),
      "indexer_budget": try number("attention.indexer.top_k"),
      "indexer_compress_ratio": ratio,
      "linear_num_key_heads": try number("ssm.group_count"),
      "linear_num_value_heads": values,
      "linear_key_head_dim": linearDim, "linear_value_head_dim": linearDim,
      "linear_conv_kernel_dim": try number("ssm.conv_kernel"),
      "output_gate_type": "sigmoid",
      "hc_count": hc, "hc_lowrank": try number("hyper_connection.low_rank"),
      "num_experts": try number("expert_count"),
      "num_experts_per_tok": try number("expert_used_count"),
      "moe_intermediate_size": try number("expert_feed_forward_length"),
      "shared_expert_intermediate_size": try number("expert_shared_feed_forward_length"),
    ]
    // Float32 token embeddings start a Float32 residual stream even with half-precision experts.
    if float32Embedding {
      config["dtype"] = "float32"
    }
    config.merge(ple) { _, new in new }
    return try JSONSerialization.data(withJSONObject: config)
  }

  private func embeddingFields(hidden: Int, eos: Int, layers: Int) throws -> [String: any Sendable]
  {
    if metadata["qwen4exp.ple.layers"] == nil {
      let minimumSize = 2
      // The MLX configuration requires dimensions even when no layer uses PLE.
      return [
        "ple_layer_ids": [Int](), "ple_embed_dim": hidden, "ple_conv_kernel_size": 1,
        "ngram_size": minimumSize, "ngram_vocab_size_base": minimumSize, "heads_per_ngram": 1,
      ]
    }
    let indices = try array("ple.layers")
    let size = try number("ple.ngram_size")
    let heads = try number("ple.heads_per_ngram")
    let width = try number("embedding_length_per_layer_input")
    let sizes = try array("ple.head_vocab_sizes")
    guard indices.count == 1, let layer = indices.first, (0..<layers).contains(layer),
      size > 1, sizes.count == (size - 1) * heads, let first = sizes.first,
      sizes.allSatisfy({ $0 > 1 && $0 <= Int32.max }),
      width * sizes.count == hidden,
      integer("qwen4exp.ple.eos_token_id") == eos
    else { throw GGUFError("Expected one compatible Qwen4 n-gram embedding layer.") }
    return [
      "ple_layer_ids": [layer + 1], "ple_embed_dim": hidden,
      "ple_conv_kernel_size": try number("ple.conv_kernel"), "ngram_size": size,
      "ngram_vocab_size_base": first, "heads_per_ngram": heads,
    ]
  }
}
