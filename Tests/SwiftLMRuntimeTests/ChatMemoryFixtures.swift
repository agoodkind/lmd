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

  enum GGUFPart: UInt32 {
    case first = 0
    case second = 1
  }

  static func qwen2GGUF(weight: Float, part: GGUFPart? = nil) -> Data {
    let width = 2
    let contextLength: UInt32 = 16
    let normalizationEpsilon: Float = 1e-5
    let rotaryBase: Float = 10_000
    let tokens = ["a", "b", "ab", "</s>"]
    var integers: [String: UInt32] = [
      "qwen2.embedding_length": UInt32(width), "qwen2.feed_forward_length": UInt32(width),
      "qwen2.context_length": contextLength, "qwen2.block_count": 1,
      "qwen2.attention.head_count": 1,
      "qwen2.attention.head_count_kv": 1, "tokenizer.ggml.eos_token_id": UInt32(tokens.count - 1),
    ]
    let floats: [String: Float] = [
      "qwen2.attention.layer_norm_rms_epsilon": normalizationEpsilon,
      "qwen2.rope.freq_base": rotaryBase,
    ]
    let strings = [
      "general.architecture": "qwen2", "tokenizer.ggml.model": "gpt2",
      "tokenizer.ggml.pre": "qwen2",
      "tokenizer.chat_template": "{{ messages[0]['content'] }}",
    ]
    let textToken: Int32 = 1
    let controlToken: Int32 = 3
    let tokenTypes = [textToken, textToken, textToken, controlToken]
    let inputTensors = [
      ("token_embd.weight", [width, tokens.count]), ("output_norm.weight", [width]),
    ]
    let vectors = [
      "attn_norm.weight", "ffn_norm.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias",
    ]
    let matrices = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
    let tensors =
      inputTensors + vectors.map { ("blk.0." + $0, [width]) }
      + matrices.map { ("blk.0." + $0 + ".weight", [width, width]) }
    let selectedTensors = selectGGUFTensors(tensors, part: part, metadata: &integers)

    var archive = GGUFWriter()
    archive.append(UInt64(selectedTensors.count))
    let arrayCount = 3
    archive.append(UInt64(integers.count + floats.count + strings.count + arrayCount))
    archive.appendMetadata(integers: integers, floats: floats, strings: strings)
    archive.appendTokenizer(tokens: tokens, types: tokenTypes)
    return archive.finish(tensors: selectedTensors, weight: weight)
  }

  private static func selectGGUFTensors(
    _ tensors: [(String, [Int])], part: GGUFPart?, metadata: inout [String: UInt32]
  ) -> [(String, [Int])] {
    guard let part else { return tensors }
    let shardCount: UInt32 = 2
    metadata["split.no"] = part.rawValue
    metadata["split.count"] = shardCount
    metadata["split.tensors.count"] = UInt32(tensors.count)
    switch part {
    case .first: return Array(tensors.dropLast())
    case .second: return Array(tensors.suffix(1))
    }
  }
}

// MARK: - GGUFWriter

private struct GGUFWriter {
  enum MetadataType: UInt32 {
    case unsignedInt = 4
    case signedInt = 5
    case float = 6
    case string = 8
    case array = 9
  }

  private var bytes = Data("GGUF".utf8)
  private let alignment = 32

  init() {
    let version: UInt32 = 3
    append(version)
  }

  mutating func append<T: FixedWidthInteger>(_ value: T) {
    withUnsafeBytes(of: value.littleEndian) { bytes.append(contentsOf: $0) }
  }

  mutating func append(_ value: String) {
    append(UInt64(value.utf8.count))
    bytes.append(contentsOf: value.utf8)
  }

  mutating func append(_ name: String, type: MetadataType) {
    append(name)
    append(type.rawValue)
  }

  mutating func beginArray(_ name: String, count: Int, element: MetadataType) {
    append(name, type: .array)
    append(element.rawValue)
    append(UInt64(count))
  }

  mutating func appendMetadata(
    integers: [String: UInt32], floats: [String: Float], strings: [String: String]
  ) {
    for (name, value) in integers.sorted(by: { $0.key < $1.key }) {
      append(name, type: .unsignedInt)
      append(value)
    }
    for (name, value) in floats.sorted(by: { $0.key < $1.key }) {
      append(name, type: .float)
      append(value.bitPattern)
    }
    for (name, value) in strings.sorted(by: { $0.key < $1.key }) {
      append(name, type: .string)
      append(value)
    }
  }

  mutating func appendTokenizer(tokens: [String], types: [Int32]) {
    beginArray("tokenizer.ggml.tokens", count: tokens.count, element: .string)
    for token in tokens { append(token) }
    beginArray("tokenizer.ggml.merges", count: 1, element: .string)
    append("a b")
    beginArray("tokenizer.ggml.token_type", count: types.count, element: .signedInt)
    for type in types { append(type) }
  }

  mutating func finish(tensors: [(String, [Int])], weight: Float) -> Data {
    let float32Storage: UInt32 = 0
    var payload = Data()
    for (name, dimensions) in tensors {
      append(name)
      append(UInt32(dimensions.count))
      for dimension in dimensions { append(UInt64(dimension)) }
      append(float32Storage)
      while !payload.count.isMultiple(of: alignment) { payload.append(0) }
      append(UInt64(payload.count))
      for _ in 0..<dimensions.reduce(1, *) {
        withUnsafeBytes(of: weight.bitPattern.littleEndian) { payload.append(contentsOf: $0) }
      }
    }
    while !bytes.count.isMultiple(of: alignment) { bytes.append(0) }
    return bytes + payload
  }
}
