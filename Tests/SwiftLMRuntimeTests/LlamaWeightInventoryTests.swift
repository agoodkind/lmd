//
//  LlamaWeightInventoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class LlamaWeightInventoryTests: XCTestCase {
  private let config = Data(
    #"{"model_type":"llama","num_hidden_layers":2,"tie_word_embeddings":true}"#.utf8)

  private struct Tensor: Encodable {
    let dtype: String
    let shape: [Int]
    let dataOffsets: [Int]
  }

  private func shard(layer: Int, elements: Int) throws -> Data {
    let suffixes = [
      "input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj",
      "self_attn.v_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj", "mlp.gate_proj",
    ]
    var names = suffixes.map { "model.layers.\(layer).\($0).weight" }
    names.append(layer == 0 ? "model.embed_tokens.weight" : "model.norm.weight")
    var fields: [String: Tensor] = [:]
    let width = elements * MemoryLayout<UInt16>.size
    for (index, name) in names.enumerated() {
      fields[name] = Tensor(
        dtype: "F16", shape: [elements], dataOffsets: [index * width, (index + 1) * width])
    }
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    return try encoder.encode(fields)
  }

  func testUsesShardSizesAndChargesTiedWeightsOncePerWorker() throws {
    var inventory = try LlamaWeightInventory(configuration: config)
    let first = try shard(layer: 0, elements: 1)
    let second = try shard(layer: 1, elements: 2)
    try inventory.add(header: second, payloadBytes: 40)
    try inventory.add(header: first, payloadBytes: 20)
    let request = try inventory.request(peers: [
      .init(id: "mini", availableBytes: 20), .init(id: "studio", availableBytes: 42),
    ])
    let data = try JSONEncoder().encode(request)
    let decoded = try JSONDecoder().decode(LayerPartitionRequest.self, from: data)
    let split = try decoded.plan()
    expect(split.assignments.map(\.usedBytes)) == [20, 42]
    let single = try inventory.request(peers: [.init(id: "only", availableBytes: 60)]).plan()
    expect(single.assignments.map(\.usedBytes)) == [60]
  }

  func testMLXShardMetadataDoesNotAffectTheWeightBudget() throws {
    var inventory = try LlamaWeightInventory(configuration: config)
    for (layer, metadata) in ["null", #"{"shape":"export","data_offsets":"custom"}"#].enumerated() {
      let tensors = try shard(layer: layer, elements: 1)
      let prefix = Data("{\"__metadata__\":\(metadata),".utf8)
      try inventory.add(header: prefix + tensors.dropFirst(), payloadBytes: 20)
    }
    let plan = try inventory.request(peers: [.init(id: "single", availableBytes: 40)]).plan()
    expect(plan.assignments.map(\.usedBytes)) == [40]
    let invalid = Data(#"{"lm_head.weight":null}"#.utf8)
    expect(try inventory.add(header: invalid, payloadBytes: 0)).to(throwError())
  }

  func testRejectsInvalidHeadersAndIncompleteWeights() throws {
    let prefix = Data([1, 2, 0, 0, 0, 0, 0, 0])
    expect(try LlamaWeightInventory.headerLength(prefix)) == 513
    expect(try LlamaWeightInventory.headerLength(prefix.dropLast())).to(throwError())
    let header = try shard(layer: 0, elements: 1)
    var inventory = try LlamaWeightInventory(configuration: config)
    expect(try inventory.add(header: header, payloadBytes: 19)).to(throwError())
    try inventory.add(header: header, payloadBytes: 20)
    expect(try inventory.add(header: header, payloadBytes: 20)).to(throwError())
    expect(try inventory.request(peers: [.init(id: "only", availableBytes: 60)])).to(throwError())
  }
}

// MARK: - LlamaWeightInventoryTests

extension LlamaWeightInventoryTests {
  private typealias Layout = [String: (dtype: String, shape: [Int])]

  private func affineConfig(tied: Bool, key: String = "quantization", model: String = "llama")
    -> Data
  {
    Data(
      """
      {
        "model_type":"\(model)", "num_hidden_layers":2, "tie_word_embeddings":\(tied),
        "hidden_size":32, "intermediate_size":32, "vocab_size":4,
        "num_attention_heads":2, "num_key_value_heads":1,
        "\(key)":{
          "group_size":32, "bits":4, "mode":"affine",
          "model.embed_tokens":{"group_size":32,"bits":8},
          "model.layers.0.mlp.up_proj":{"group_size":32,"bits":8},
          "model.layers.0.self_attn.o_proj":false
        }
      }
      """.utf8)
  }

  private func affineLayout() -> Layout {
    var layout = Layout()
    let width = 32
    let rows = 16
    let vocabulary = 4
    let wide = 8
    func packed(_ path: String, rows: Int, bits: Int = 4) {
      layout[path + ".weight"] = ("U32", [rows, bits])
      layout[path + ".scales"] = ("BF16", [rows, 1])
      layout[path + ".biases"] = ("BF16", [rows, 1])
    }
    packed("model.embed_tokens", rows: vocabulary, bits: wide)
    packed("lm_head", rows: vocabulary)
    layout["model.norm.weight"] = ("F16", [width])
    for layer in 0...1 {
      let prefix = "model.layers.\(layer)."
      for norm in ["input_layernorm", "post_attention_layernorm"] {
        layout[prefix + norm + ".weight"] = ("F16", [width])
      }
      for name in ["self_attn.q_proj", "mlp.down_proj", "mlp.gate_proj"] {
        packed(prefix + name, rows: width)
      }
      for name in ["self_attn.k_proj", "self_attn.v_proj"] {
        packed(prefix + name, rows: rows)
      }
      if layer == 0 {
        layout[prefix + "self_attn.o_proj.weight"] = ("F16", [width, width])
        packed(prefix + "mlp.up_proj", rows: width, bits: wide)
      } else {
        packed(prefix + "self_attn.o_proj", rows: width)
        packed(prefix + "mlp.up_proj", rows: width)
      }
    }
    return layout
  }

  private func inventory(_ layout: Layout, config: Data) throws -> LlamaWeightInventory {
    var result = try LlamaWeightInventory(configuration: config)
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    // Keep the scales and biases in a different file from the packed weights.
    for matrices in [false, true] {
      var fields: [String: Tensor] = [:]
      var offset = 0
      for (name, tensor) in layout where name.hasSuffix(".weight") == matrices {
        let width = tensor.dtype == "U32" ? MemoryLayout<UInt32>.size : MemoryLayout<UInt16>.size
        let end = offset + tensor.shape.reduce(width, *)
        fields[name] = Tensor(dtype: tensor.dtype, shape: tensor.shape, dataOffsets: [offset, end])
        offset = end
      }
      try result.add(header: encoder.encode(fields), payloadBytes: UInt64(offset))
    }
    return result
  }

  func testAffineBudgetIncludesOverridesAndOneTiedMatrixPerWorker() throws {
    let layout = affineLayout()
    let tied = try inventory(layout, config: affineConfig(tied: true))
    let request = try tied.request(peers: [
      .init(id: "first", availableBytes: 6_032), .init(id: "last", availableBytes: 4_176),
    ])
    let split = try request.plan()
    // Four-bit groups use 20 bytes. Eight-bit groups use 36. Each norm adds 64 bytes.
    expect(split.assignments.map(\.usedBytes)) == [6_032, 4_176]
    let single = try tied.request(peers: [.init(id: "one", availableBytes: 10_064)]).plan()
    expect(single.assignments.first?.usedBytes) == 10_064
    let short = try tied.request(peers: [.init(id: "one", availableBytes: 10_063)])
    expect(try short.plan()).to(throwError(LayerPartitionRequest.PlanningError.infeasible))
    let untied = try inventory(
      layout, config: affineConfig(tied: false, key: "quantization_config"))
    let separate = try untied.request(peers: [.init(id: "one", availableBytes: 10_144)]).plan()
    expect(separate.assignments.first?.usedBytes) == 10_144
  }

  func testQwen2ChargesProjectionBiasesSeparatelyFromAffineBiases() throws {
    let config = affineConfig(tied: true, model: "qwen2")
    var layout = affineLayout()
    for layer in 0...1 {
      let prefix = "model.layers.\(layer).self_attn."
      layout[prefix + "q_proj.bias"] = ("BF16", [32])
      layout[prefix + "k_proj.bias"] = ("BF16", [16])
      layout[prefix + "v_proj.bias"] = ("BF16", [16])
    }
    // Each layer adds 64 BF16 values to the existing affine matrices.
    let measured = try inventory(layout, config: config)
    let request = try measured.request(peers: [
      .init(id: "first", availableBytes: 6_160), .init(id: "last", availableBytes: 4_304),
    ])
    expect(try request.plan().assignments.map(\.usedBytes)) == [6_160, 4_304]
    let short = try measured.request(peers: [
      .init(id: "first", availableBytes: 6_159), .init(id: "last", availableBytes: 4_304),
    ])
    expect(try short.plan()).to(throwError(LayerPartitionRequest.PlanningError.infeasible))
    let peers = [LayerPartitionRequest.Peer(id: "one", availableBytes: .max)]
    let llama = try inventory(layout, config: affineConfig(tied: true))
    expect(try llama.request(peers: peers)).to(throwError())
    let key = "model.layers.0.self_attn.k_proj.bias"
    layout[key] = nil
    let missing = try inventory(layout, config: config)
    expect(try missing.request(peers: peers)).to(throwError())
    layout[key] = ("BF16", [32])
    let malformed = try inventory(layout, config: config)
    expect(try malformed.request(peers: peers)).to(throwError())
  }

  func testIncompleteOrMismatchedAffineTensorsCannotProduceAPlan() throws {
    let layout = affineLayout()
    let path = "model.layers.0.mlp.up_proj"
    let parameters = affineConfig(tied: true)
    func reject(_ fields: Layout) throws {
      let candidate = try inventory(fields, config: parameters)
      expect(try candidate.request(peers: [.init(id: "one", availableBytes: 100_000)]))
        .to(throwError())
    }
    for suffix in [".weight", ".scales", ".biases"] {
      var missing = layout
      missing[path + suffix] = nil
      try reject(missing)
    }
    var mismatch = layout
    mismatch[path + ".scales"] = ("F16", [32, 1])
    try reject(mismatch)
    mismatch[path + ".scales"] = ("BF16", [16, 1])
    try reject(mismatch)
    mismatch = layout
    mismatch[path + ".weight"] = ("U32", [32, 4])
    try reject(mismatch)
    mismatch = layout
    for suffix in [".weight", ".scales", ".biases"] {
      mismatch["model.layers.0.self_attn.o_proj" + suffix] =
        layout["model.layers.1.self_attn.o_proj" + suffix]
    }
    try reject(mismatch)
    mismatch = layout
    mismatch[path + ".weight"] = ("U32", [32, 16])
    mismatch[path + ".scales"] = ("BF16", [32, 2])
    mismatch[path + ".biases"] = ("BF16", [32, 2])
    try reject(mismatch)
  }

  func testQwen3RejectsIncompatibleAttentionMetadataBeforePlanning() {
    let fields = [
      #""head_dim":8,"attention_bias":true"#,
      #""head_dim":8,"use_sliding_window":true,"sliding_window":128"#,
      #""head_dim":8,"layer_types":["full_attention","sliding_attention"]"#,
      #""head_dim":8,"num_experts":4"#,
      #""head_dim":8,"rope_scaling":{"type":"linear","factor":2}"#,
      #""head_dim":8,"rope_parameters":{"rope_theta":2000}"#,
      #""head_dim":8,"partial_rotary_factor":0.5"#,
      #""head_dim":7"#,
      #""head_dim":2147483646"#,
      #""hidden_act":"silu""#,
    ]
    for field in fields {
      let metadata = """
        {"model_type":"qwen3","num_hidden_layers":2,"hidden_size":32,"num_attention_heads":4,
        "num_key_value_heads":2,"intermediate_size":64,"vocab_size":32,\(field)}
        """
      expect(try LlamaWeightInventory(configuration: Data(metadata.utf8))).to(throwError())
    }
  }

  func testRejectsUnsupportedOrConflictingQuantizationBeforePlanning() {
    for fields in [
      #""quantization":{"group_size":16,"bits":4}"#,
      #""quantization":{"group_size":32,"bits":7}"#,
      #""quantization_config":{"group_size":64,"bits":4,"mode":"mxfp4"}"#,
      #""quantization":{"group_size":32,"bits":4,"lm_head":{"bits":8}}"#,
      #""quantization":{"group_size":64,"bits":4},"quantization_config":{"group_size":32,"bits":4}"#,
    ] {
      let metadata = """
        {"model_type":"llama","num_hidden_layers":2,"tie_word_embeddings":true,\(fields)}
        """
      expect(try LlamaWeightInventory(configuration: Data(metadata.utf8))).to(throwError())
    }
  }
}
