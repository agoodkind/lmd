//
//  GGUFDenseLayout.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct GGUFDenseLayout: Sendable {
  public let architecture: String
  public let context: Int
  public let hidden: Int
  public let count: Int
  public let heads: Int
  public let kvHeads: Int
  public let head: Int
  public let intermediate: Int
  public let vocab: Int
  public private(set) var configuration = Data()
  public private(set) var weights: [String: GGUFArchive.Tensor] = [:]

  public init(_ file: GGUFArchive, rowBudget: Int) throws {
    guard case .text(let arch) = file.metadata["general.architecture"],
      ["qwen2", "qwen3", "qwen3vl", "llama"].contains(arch),
      file.metadata["\(arch).expert_count"] == nil,
      file.metadata["\(arch).attention.sliding_window"] == nil
    else {
      throw GGUFError("Unsupported GGUF text architecture or attention layout.")
    }
    _ = try GGUFVocabulary(
      metadata: file.metadata, embeddingCount: file.tensors["token_embd.weight"]?.shape.first)
    let matrixRank = 2
    let minimumTensors = 9
    let rotaryPair = 2
    func dimension(_ key: String) throws -> Int {
      guard let value = file.integer("\(arch).\(key)"), value > 0, value <= Int32.max
      else {
        throw GGUFError("Missing or invalid \(arch).\(key).")
      }
      return value
    }
    func parameter(_ key: String) throws -> Float {
      guard case .float(let value) = file.metadata["\(arch).\(key)"], value.isFinite,
        value > 0
      else {
        throw GGUFError("Missing or invalid \(arch).\(key).")
      }
      return value
    }

    hidden = try dimension("embedding_length")
    intermediate = try dimension("feed_forward_length")
    heads = try dimension("attention.head_count")
    kvHeads = try dimension("attention.head_count_kv")
    count = try dimension("block_count")
    context = try dimension("context_length")
    let theta = try parameter("rope.freq_base")
    guard let query = file.tensors["blk.0.attn_q.weight"], query.shape.count == matrixRank,
      query.shape[0].isMultiple(of: heads),
      heads.isMultiple(of: kvHeads), count <= file.tensors.count / minimumTensors,
      let embeddings = file.tensors["token_embd.weight"], embeddings.shape.count == matrixRank
    else { throw GGUFError("Inconsistent \(arch) dimensions.") }
    head = query.shape[0] / heads
    guard head.isMultiple(of: rotaryPair), arch != "qwen2" || query.shape[0] == hidden else {
      throw GGUFError("Unsupported attention head dimensions.")
    }
    for key in ["attention.key_length", "attention.value_length", "rope.dimension_count"]
    where file.metadata["\(arch).\(key)"] != nil {
      guard try dimension(key) == head else { throw GGUFError("Inconsistent \(key).") }
    }
    vocab = embeddings.shape[0]
    let tied = file.tensors["output.weight"] == nil

    self.architecture = arch
    configuration = try configuration(file: file, tied: tied, theta: theta, parameter: parameter)
    weights = try bind(file: file, rowBudget: rowBudget, tied: tied)
  }

  private func bind(
    file: GGUFArchive,
    rowBudget: Int,
    tied: Bool
  ) throws -> [String: GGUFArchive.Tensor] {
    var result: [String: GGUFArchive.Tensor] = [:]
    func include(_ key: String, _ path: String, _ shape: [Int]) throws {
      guard let tensor = file.tensors["\(key).weight"], tensor.shape == shape else {
        throw GGUFError("Expected \(key).weight with shape \(shape).")
      }
      result[path] = tensor
    }
    try include("token_embd", "model.embed_tokens", [vocab, hidden])
    try include("output_norm", "model.norm", [hidden])
    if !tied {
      try include("output", "lm_head", [vocab, hidden])
      result["model.embed_tokens"] = try file.tensors["token_embd.weight"]?.inputRows(
        budget: rowBudget)
    }
    for index in 0..<count {
      let src = "blk.\(index)"
      let dst = "model.layers.\(index)"
      try include("\(src).attn_norm", "\(dst).input_layernorm", [hidden])
      try include("\(src).ffn_norm", "\(dst).post_attention_layernorm", [hidden])
      if architecture == "qwen3" || architecture == "qwen3vl" {
        try include("\(src).attn_q_norm", "\(dst).self_attn.q_norm", [head])
        try include("\(src).attn_k_norm", "\(dst).self_attn.k_norm", [head])
      }
      if architecture == "qwen2" {
        for projection in ["q", "k", "v"] {
          let key = "\(src).attn_\(projection).bias"
          let size = head * (projection == "q" ? heads : kvHeads)
          guard let bias = file.tensors[key], bias.shape == [size] else {
            throw GGUFError("Expected \(key) with \(size) values.")
          }
          result["\(dst).self_attn.\(projection)_proj.bias"] = bias
        }
      }
      try include("\(src).attn_q", "\(dst).self_attn.q_proj", [head * heads, hidden])
      try include("\(src).attn_k", "\(dst).self_attn.k_proj", [head * kvHeads, hidden])
      try include("\(src).attn_v", "\(dst).self_attn.v_proj", [head * kvHeads, hidden])
      try include("\(src).attn_output", "\(dst).self_attn.o_proj", [hidden, head * heads])
      try include("\(src).ffn_gate", "\(dst).mlp.gate_proj", [intermediate, hidden])
      try include("\(src).ffn_up", "\(dst).mlp.up_proj", [intermediate, hidden])
      try include("\(src).ffn_down", "\(dst).mlp.down_proj", [hidden, intermediate])
    }
    guard result.count + (file.tensors["rope_freqs.weight"] == nil ? 0 : 1) == file.tensors.count
    else {
      throw GGUFError("The checkpoint includes unsupported \(architecture) tensors.")
    }
    return result
  }

  private func configuration(
    file: GGUFArchive,
    tied: Bool,
    theta: Float,
    parameter: (String) throws -> Float
  ) throws -> Data {
    var config: [String: any Sendable] = [
      "model_type": architecture == "qwen3vl" ? "qwen3" : architecture,
      "hidden_size": hidden, "num_hidden_layers": count,
      "intermediate_size": intermediate, "num_attention_heads": heads,
      "num_key_value_heads": kvHeads, "head_dim": head, "vocab_size": vocab,
      "rms_norm_eps": try parameter("attention.layer_norm_rms_epsilon"),
      "rope_theta": theta, "tie_word_embeddings": tied,
      "max_position_embeddings": context,
      // Llama GGUF stores adjacent rotary pairs in the Q and K projection rows.
      "rope_traditional": architecture == "llama",
    ]
    let frequencies = file.tensors["rope_freqs.weight"]
    if let frequencies {
      guard architecture == "llama" else { throw GGUFError("Unexpected rotary tensor.") }
      config["rope_scaling"] = try Self.llamaScaling(frequencies, head: head, theta: theta)
    }
    if let scaling = file.metadata["\(architecture).rope.scaling.type"] {
      switch scaling {
      case .text("none"): break
      case .text("llama3") where frequencies != nil: break
      case .text("linear") where frequencies == nil && architecture != "qwen3vl":
        config["rope_scaling"] =
          [
            "type": "linear", "factor": try parameter("rope.scaling.factor"),
          ] as [String: any Sendable]
      default: throw GGUFError("Unsupported RoPE scaling for \(architecture).")
      }
    }
    if let eos = file.integer("tokenizer.ggml.eos_token_id") {
      guard (0..<vocab).contains(eos) else { throw GGUFError("Invalid EOS token.") }
      var stop = [eos]
      for name in ["eot", "eom"] {
        if let id = file.integer("tokenizer.ggml.\(name)_token_id") {
          guard (0..<vocab).contains(id) else {
            throw GGUFError("Invalid \(name) token.")
          }
          if !stop.contains(id) { stop.append(id) }
        }
      }
      config["eos_token_id"] = stop
    }

    return try JSONSerialization.data(withJSONObject: config)
  }

  // Only convert a frequency vector when MLX can reproduce every frequency.
  private static func llamaScaling(
    _ tensor: GGUFArchive.Tensor, head: Int, theta: Float
  ) throws -> [String: any Sendable] {
    let pair = 2
    let originalContext = 8_192
    let lowFactor = 1
    let highFactor = 4
    let tolerance: Float = 0.0001
    guard tensor.storage == .f32, tensor.shape == [head / pair] else {
      throw GGUFError("Invalid Llama 3 rotary frequencies.")
    }
    let values = tensor.data.withUnsafeBytes { input in
      (0..<head / pair).map { index in
        input.loadUnaligned(fromByteOffset: index * MemoryLayout<Float>.stride, as: Float.self)
      }
    }
    guard let factor = values.last, factor.isFinite, factor > 1 else {
      throw GGUFError("Invalid Llama 3 frequency factor.")
    }
    for (index, actual) in values.enumerated() {
      let wavelength = Float(pair) * Float.pi * pow(theta, Float(index * pair) / Float(head))
      let smooth = min(
        1, max(0, (Float(originalContext) / wavelength - 1) / Float(highFactor - lowFactor)))
      let expected = 1 / ((1 - smooth) / factor + smooth)
      guard abs(actual - expected) <= tolerance * expected else {
        throw GGUFError("Unsupported Llama 3 frequency vector.")
      }
    }
    return [
      "rope_type": "llama3", "factor": factor, "original_max_position_embeddings": originalContext,
      "low_freq_factor": lowFactor, "high_freq_factor": highFactor,
    ]
  }
}
