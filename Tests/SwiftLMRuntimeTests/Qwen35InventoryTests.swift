//
//  Qwen35InventoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class Qwen35InventoryTests: XCTestCase {
  private struct Tensor: Encodable {
    let dtype: String
    let shape: [Int]
    let dataOffsets: [Int]
  }

  private func configuration(extra: String = "", root: String = "") -> Data {
    Data(
      """
      {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":64,
       "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,
       "intermediate_size":128,"vocab_size":4,"linear_num_key_heads":1,
       "linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,
       "linear_conv_kernel_dim":4,"full_attention_interval":2\(extra)},
       "tie_word_embeddings":true,"eos_token_id":[2,3]\(root)}
      """.utf8)
  }

  func testFlattensTextSettingsAndPreservesRotaryAndQuantizationPaths() throws {
    let data = configuration(
      extra: """
        ,"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.5}
        """,
      root: """
        ,"quantization":{"bits":4,"group_size":32,
         "language_model.model.layers.0.linear_attn.in_proj_z":false,
         "model.language_model.layers.1.mlp.up_proj":{"bits":8,"group_size":32}}
        """)
    let flat = try PartitionArchitecture.validatedConfiguration(data, preserving: JSONValue.self)
    let fields = try JSONDecoder().decode([String: JSONValue].self, from: flat)
    expect(fields["model_type"]) == .string("qwen3_5_text")
    expect(fields["text_config"]) == nil
    expect(fields["rope_parameters"]) == nil
    expect(fields["rope_theta"]) == .int(10_000_000)
    expect(fields["partial_rotary_factor"]) == .double(0.5)
    let schedule: JSONValue = .array([.string("linear_attention"), .string("full_attention")])
    expect(fields["layer_types"]) == schedule
    expect(fields["tie_word_embeddings"]) == .bool(true)
    expect(fields["eos_token_id"]) == .array([.int(2), .int(3)])
    expect(fields["hidden_act"]) == .string("silu")
    expect(fields["max_position_embeddings"]) == .int(131_072)
    let quantization = try LlamaQuantization(configuration: flat)
    expect(quantization.settings(for: "model.layers.0.linear_attn.in_proj_z")) == nil
    expect(quantization.settings(for: "model.layers.1.mlp.up_proj")?.bits) == 8
    let second = try PartitionArchitecture.validatedConfiguration(flat, preserving: JSONValue.self)
    expect(try JSONDecoder().decode([String: JSONValue].self, from: second)) == fields
  }

  func testExplicitLayerOrderOverridesTheInterval() throws {
    let metadata = configuration(extra: #","layer_types":["full_attention","linear_attention"]"#)
    let flat = try PartitionArchitecture.validatedConfiguration(
      metadata, preserving: JSONValue.self)
    let model = try Qwen35PartitionConfiguration(configuration: flat)
    let first = try model.layerShapes(0)
    let second = try model.layerShapes(1)
    expect(first["self_attn.q_proj.weight"]) == [128, 64]
    expect(first["self_attn.k_proj.weight"]) == [32, 64]
    expect(second["linear_attn.conv1d.weight"]) == [128, 4, 1]
    expect(second["linear_attn.A_log"]) == [2]
    expect(try model.layerShapes(2)).to(throwError())
  }

  func testRejectsUnsupportedSchedulesScalingAndDimensions() throws {
    for extra in [
      #","num_experts":4"#, #","attention_bias":true"#, #","attn_output_gate":false"#,
      #","layer_types":["sliding_attention","linear_attention"]"#,
      #","layer_types":["linear_attention"]"#,
      #","rope_parameters":{"rope_type":"linear","factor":2}"#,
      #","partial_rotary_factor":0.03125"#,
    ] {
      expect(try LlamaWeightInventory(configuration: self.configuration(extra: extra)))
        .to(throwError())
    }
    let source = try XCTUnwrap(String(data: configuration(), encoding: .utf8))
    for (field, replacement) in [
      (#""num_attention_heads":2"#, #""num_attention_heads":0"#),
      (#""linear_num_key_heads":1"#, #""linear_num_key_heads":3"#),
      (#""linear_conv_kernel_dim":4"#, #""linear_conv_kernel_dim":1"#),
      (#""linear_value_head_dim":32"#, #""linear_value_head_dim":2147483647"#),
      (#""head_dim":32"#, #""head_dim":33"#),
      (#""head_dim":32"#, #""head_dim":2147483647"#),
      (#""full_attention_interval":2"#, #""full_attention_interval":0"#),
    ] {
      let broken = source.replacingOccurrences(of: field, with: replacement)
      expect(try LlamaWeightInventory(configuration: Data(broken.utf8))).to(throwError())
    }
  }

  private func fixture() -> [String: [Int]] {
    var weights: [String: [Int]] = [
      "model.embed_tokens.weight": [4, 64],
      "model.norm.weight": [64],
      "vision_tower.patch_embed.weight": [8, 8],
      "mtp.fc.weight": [64, 128],
    ]
    for layer in 0...1 {
      let prefix = "model.layers.\(layer)."
      weights[prefix + "input_layernorm.weight"] = [64]
      weights[prefix + "post_attention_layernorm.weight"] = [64]
      weights[prefix + "mlp.up_proj.weight"] = [128, 64]
      weights[prefix + "mlp.gate_proj.weight"] = [128, 64]
      weights[prefix + "mlp.down_proj.weight"] = [64, 128]
    }
    let linear = "model.layers.0.linear_attn."
    weights[linear + "in_proj_qkv.weight"] = [128, 64]
    weights[linear + "in_proj_z.weight"] = [64, 64]
    weights[linear + "in_proj_a.weight"] = [2, 64]
    weights[linear + "in_proj_b.weight"] = [2, 64]
    weights[linear + "out_proj.weight"] = [64, 64]
    weights[linear + "conv1d.weight"] = [128, 4, 1]
    weights[linear + "norm.weight"] = [32]
    weights[linear + "A_log"] = [2]
    weights[linear + "dt_bias"] = [2]
    let attention = "model.layers.1.self_attn."
    weights[attention + "q_proj.weight"] = [128, 64]
    weights[attention + "k_proj.weight"] = [32, 64]
    weights[attention + "v_proj.weight"] = [32, 64]
    weights[attention + "o_proj.weight"] = [64, 64]
    weights[attention + "q_norm.weight"] = [32]
    weights[attention + "k_norm.weight"] = [32]
    return weights
  }

  private func inventory(_ weights: [String: [Int]], packed: Set<String> = [], root: String = "")
    throws -> LlamaWeightInventory
  {
    var result = try LlamaWeightInventory(configuration: configuration(root: root))
    for auxiliary in [false, true] {
      var fields: [String: Tensor] = [:]
      var offset = 0
      for (name, shape) in weights {
        let parameters = name.hasSuffix(".scales") || name.hasSuffix(".biases")
        guard auxiliary == parameters else { continue }
        let width = packed.contains(name) ? MemoryLayout<UInt32>.size : MemoryLayout<UInt16>.size
        let end = offset + shape.reduce(width, *)
        fields[name] = Tensor(
          dtype: packed.contains(name) ? "U32" : "F16", shape: shape, dataOffsets: [offset, end])
        offset = end
      }
      if !fields.isEmpty {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        try result.add(header: encoder.encode(fields), payloadBytes: UInt64(offset))
      }
    }
    return result
  }

  func testHybridBudgetsChargeTheTiedEmbeddingOncePerEndpoint() throws {
    let plain = try inventory(fixture())
    let single = try plain.request(peers: [.init(id: "one", availableBytes: .max)])
    expect(single.layerBytes) == [83_784, 82_304]
    expect(single.firstOverheadBytes) == 512
    expect(single.lastOverheadBytes) == 128
    let sizes = try plain.qwenTensorSizes()
    expect(sizes["mtp.fc.weight"]) == nil
    expect(sizes["vision_tower.patch_embed.weight"]) == nil
    var raw = fixture()
    raw["model.layers.0.linear_attn.conv1d.weight"] = [128, 1, 4]
    let converted = try inventory(raw)
    let request = try converted.request(peers: [
      .init(id: "first", availableBytes: 84_296), .init(id: "last", availableBytes: 82_944),
    ])
    expect(try request.plan().assignments.map(\.usedBytes)) == [84_296, 82_944]
  }

  func testShardedAffineParametersUseCanonicalPathsAndGatedQueryWidth() throws {
    let metadata = """
      ,"quantization":{"bits":4,"group_size":32,
       "language_model.model.layers.0.linear_attn.in_proj_qkv":{"bits":8,"group_size":32}}
      """
    var weights = fixture()
    let linear = "model.layers.0.linear_attn.in_proj_qkv"
    let attention = "model.layers.1.self_attn.q_proj"
    for path in [linear, attention] {
      weights[path + ".weight"] = [128, path == linear ? 16 : 8]
      weights[path + ".scales"] = [128, 2]
      weights[path + ".biases"] = [128, 2]
    }
    let named = Dictionary(
      uniqueKeysWithValues: weights.map { key, shape in
        let name = key.replacingOccurrences(of: "model.", with: "model.language_model.")
        return (name, shape)
      })
    let packed: Set<String> = [
      "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
      "model.language_model.layers.1.self_attn.q_proj.weight",
    ]
    let measured = try inventory(named, packed: packed, root: metadata)
    let result = try measured.request(peers: [.init(id: "single", availableBytes: .max)])
    expect(result.layerBytes) == [76_616, 71_040]
    expect(try measured.qwenTensorSizes()[linear + ".weight"]) == 8_192
  }

  func testRejectsGlobalScaleOnBothDenseAndAffineProjections() throws {
    let path = "model.layers.0.linear_attn.in_proj_z"
    let peers = [LayerPartitionRequest.Peer(id: "one", availableBytes: .max)]
    var weights = fixture()
    weights[path + ".global_scale"] = [1]
    let dense = try inventory(weights)
    expect(try dense.request(peers: peers)).to(throwError())
    let settings = #","quantization":{"bits":4,"group_size":32}"#
    weights[path + ".weight"] = [64, 8]
    weights[path + ".scales"] = [64, 2]
    weights[path + ".biases"] = [64, 2]
    let packed: Set<String> = [path + ".weight"]
    let affine = try inventory(weights, packed: packed, root: settings)
    expect(try affine.request(peers: peers)).to(throwError())
    weights[path + ".global_scale"] = nil
    let valid = try inventory(weights, packed: packed, root: settings)
    expect(try valid.request(peers: peers).layerBytes.first) == 78_152
  }

  func testRejectsMissingRecurrentParametersAndWrongShapes() throws {
    for key in [
      "model.layers.0.linear_attn.A_log", "model.layers.0.linear_attn.dt_bias",
      "model.layers.0.linear_attn.conv1d.weight", "model.layers.1.self_attn.q_proj.weight",
      "model.layers.1.self_attn.k_norm.weight",
    ] {
      var weights = fixture()
      weights[key] = [64]
      let invalid = try inventory(weights)
      expect(try invalid.request(peers: [.init(id: "one", availableBytes: .max)])).to(throwError())
      weights[key] = nil
      let missing = try inventory(weights)
      expect(try missing.request(peers: [.init(id: "one", availableBytes: .max)])).to(throwError())
    }
    var aliases = fixture()
    aliases["language_model.model.norm.weight"] = [64]
    expect(try self.inventory(aliases)).to(throwError())
  }
}
