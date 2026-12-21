//
//  GGUFQwenMetadata+Qwen35.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

extension GGUFQwenMetadata {
  private func schedule(count: Int, mtp: Int) throws -> [String] {
    let key = "\(arch).attention.recurrent_layers"
    if let layout = metadata[key] {
      guard case .integers(let flags) = layout,
        flags.count == count || (flags.count == count + mtp && flags.last == 0),
        flags.allSatisfy({ $0 == 0 || $0 == 1 })
      else {
        throw GGUFError("Invalid \(key) array.")
      }
      return flags.prefix(count).map { $0 == 1 ? "linear_attention" : "full_attention" }
    }
    // GGML uses every fourth layer for full attention when the interval is absent.
    let defaultInterval = 4
    let interval =
      metadata["\(arch).full_attention_interval"] == nil
      ? defaultInterval : try number("full_attention_interval")
    return (1...count).map { layer in
      layer.isMultiple(of: interval) ? "full_attention" : "linear_attention"
    }
  }

  public func qwen35Configuration(tokenizer: GGUFVocabulary) throws -> Data {
    let mtp = try predictionLayers()
    let count = try number("block_count") - mtp
    let minimumTensors = 8
    guard count > 0, count <= tensorNames.count / minimumTensors else {
      throw GGUFError("Incomplete Qwen3.5 layer table.")
    }
    var fields = try attentionFields(tokenizer: tokenizer, count: count, mtp: mtp)
    try addExperts(to: &fields)
    return try JSONSerialization.data(withJSONObject: fields)
  }

  private func predictionLayers() throws -> Int {
    let denseKey = "\(arch).leading_dense_block_count"
    if metadata[denseKey] != nil, integer(denseKey) != 0 {
      throw GGUFError("Unsupported \(denseKey).")
    }
    let predictionKey = "\(arch).nextn_predict_layers"
    let mtp: Int
    if metadata[predictionKey] == nil {
      mtp = 0
    } else {
      guard let layers = integer(predictionKey), (0...1).contains(layers) else {
        throw GGUFError("Expected zero or one Qwen3.5 prediction layer.")
      }
      mtp = layers
    }
    if let scaling = metadata["\(arch).rope.scaling.type"] {
      guard case .text("none") = scaling else {
        throw GGUFError("Unsupported Qwen3.5 RoPE scaling.")
      }
    }
    guard metadata["\(arch).attention.sliding_window"] == nil else {
      throw GGUFError("Unsupported Qwen3.5 sliding window attention.")
    }
    return mtp
  }

  private func attentionFields(tokenizer: GGUFVocabulary, count: Int, mtp: Int) throws -> [String:
    any Sendable]
  {
    let moe = arch == "qwen35moe"
    let sectionCount = 4
    let axisCount = 3
    let pairWidth = 2
    let types = try schedule(count: count, mtp: mtp)
    let heads = try number("attention.head_count")
    let kv = try number("attention.head_count_kv")
    let dim = try number("attention.key_length")
    let rotary = try number("rope.dimension_count")
    let keyHeads = try number("ssm.group_count")
    let valueHeads = try number("ssm.time_step_rank")
    let state = try number("ssm.state_size")
    let inner = try number("ssm.inner_size")
    guard try number("attention.value_length") == dim, heads.isMultiple(of: kv),
      dim * heads <= Int(Int32.max) / pairWidth, rotary <= dim, rotary.isMultiple(of: pairWidth),
      case .integers(let sections) = metadata["\(arch).rope.dimension_sections"],
      sections.count == sectionCount, sections.last == 0,
      sections.allSatisfy({ (0...rotary).contains($0) }),
      sections.reduce(0, +) * pairWidth == rotary, state * valueHeads == inner,
      valueHeads.isMultiple(of: keyHeads), pairWidth * (state * keyHeads + inner) <= Int32.max
    else { throw GGUFError("Inconsistent Qwen3.5 attention dimensions.") }
    let theta = try real("rope.freq_base")
    let factor = Float(rotary) / Float(dim)
    guard Int(Float(dim) * factor) == rotary else {
      throw GGUFError("MLX cannot represent the Qwen3.5 rotary dimension.")
    }
    var fields: [String: any Sendable] = [
      "model_type": moe ? "qwen3_5_moe" : "qwen3_5",
      "hidden_size": try number("embedding_length"),
      "vocab_size": tokenizer.tokens.count, "eos_token_id": tokenizer.eos,
      "max_position_embeddings": try number("context_length"),
      "num_hidden_layers": count, "layer_types": types,
      "tie_word_embeddings": !tensorNames.contains("output.weight"),
      "rms_norm_eps": try real("attention.layer_norm_rms_epsilon"),
      "rope_parameters": [
        "type": "default", "partial_rotary_factor": factor,
        "rope_theta": theta, "mrope_section": Array(sections.prefix(axisCount)),
      ] as [String: any Sendable],
      "head_dim": dim, "num_attention_heads": heads, "num_key_value_heads": kv,
      "linear_num_value_heads": valueHeads, "linear_num_key_heads": keyHeads,
      "linear_key_head_dim": state, "linear_value_head_dim": state,
      "linear_conv_kernel_dim": try number("ssm.conv_kernel"),
    ]
    if mtp > 0 {
      fields["mtp_num_hidden_layers"] = mtp
      fields["mtp_use_dedicated_embeddings"] =
        tensorNames.contains("blk.\(count).nextn.embed_tokens.weight")
    }
    return fields
  }

  private func addExperts(to fields: inout [String: any Sendable]) throws {
    if arch == "qwen35moe" {
      let experts = try number("expert_count")
      let active = try number("expert_used_count")
      guard active <= experts else { throw GGUFError("Too many active Qwen3.5 experts.") }
      let width = try number("expert_feed_forward_length")
      fields["num_experts"] = experts
      fields["num_experts_per_tok"] = active
      fields["moe_intermediate_size"] = width
      fields["shared_expert_intermediate_size"] = try number(
        "expert_shared_feed_forward_length")
      fields["norm_topk_prob"] = true
      fields["intermediate_size"] = width
    } else {
      guard metadata["\(arch).expert_count"] == nil else {
        throw GGUFError("Dense Qwen3.5 cannot load expert metadata.")
      }
      fields["intermediate_size"] = try number("feed_forward_length")
    }
  }
}
