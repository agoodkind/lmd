//
//  GGUFQwen35MTPTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXNN
import Nimble
import Tokenizers
import XCTest

private let log = AppLogger.logger(category: "GGUFQwen35MTPTests")

final class GGUFQwen35MTPTests: XCTestCase {
  private struct Reference: Encodable {
    let content: String
    let resident: Int64
    let streamed: Int64
    let expertBytes: Int64
  }

  func testExportStreamedMTPTargetForBroker() async throws {
    let environment = ProcessInfo.processInfo.environment
    guard
      let path = environment["LMD_GGUF_MTP_FIXTURE_DIR"]
        ?? environment["TEST_RUNNER_LMD_GGUF_MTP_FIXTURE_DIR"]
    else { throw XCTSkip("Set LMD_GGUF_MTP_FIXTURE_DIR to export the checkpoint.") }
    guard path.hasPrefix("/") else {
      throw CocoaError(.fileWriteInvalidFileName, userInfo: [NSFilePathErrorKey: path])
    }
    guard mkdir(path, 0o700) == 0 else {
      throw NSError(
        domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSFilePathErrorKey: path])
    }
    let directory = URL(fileURLWithPath: path, isDirectory: true)
    let url = directory.appendingPathComponent("qwen35-moe-mtp.gguf")
    let tensors = try checkpoint()
    var archive = FixtureWriter()
    try archive.encode(tensors).write(to: url)
    let resident = try GGUFModelInfo.inspect(url: url, includeVision: false)
    let streamed = try GGUFModelInfo.inspect(
      url: url, includeVision: false, streamExperts: true, includePrediction: true)
    let experts = try XCTUnwrap(streamed.expertStreaming)
    expect(resident.mtpLayers) == 1
    expect(resident.weightBytes) == streamed.weightBytes + experts.streamedBytes
    let reference = Reference(
      content: try await generateReply(from: url),
      resident: resident.weightBytes,
      streamed: streamed.weightBytes,
      expertBytes: experts.streamedBytes)
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    encoder.outputFormatting = [.sortedKeys]
    try encoder.encode(reference).write(to: directory.appendingPathComponent("reference.json"))
    log.debug("gguf.fixture_exported path=\(url.path, privacy: .public)")
  }

  func testStreamedGGUFMatchesResident() async throws {
    let url = FileManager.default.temporaryDirectory
      .appendingPathComponent("\(UUID().uuidString).gguf")
    var archive = FixtureWriter()
    try archive.encode(checkpoint()).write(to: url)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    let resident = try await LLMModelFactory.shared.load(
      from: url, using: #huggingFaceTokenizerLoader())
    let streamed = try await ExpertModelLoader.load(
      configuration: ResolvedModelConfiguration(directory: url),
      using: #huggingFaceTokenizerLoader())
    let experts = try XCTUnwrap((streamed.model as? Qwen35Model)?.expertStreaming)
    let tokens = LMInput.Text(tokens: MLXArray([36, 37, 38], [1, 3]))
    let expected = resident.model(tokens, cache: nil, state: nil).logits
    let actual = streamed.model(tokens, cache: nil, state: nil).logits
    expect(allClose(actual, expected, rtol: 1e-5, atol: 1e-5).item(Bool.self)) == true
    try experts.throwIfFailed()
    expect(experts.metrics().readCount) > 0
  }

  private func generateReply(from url: URL) async throws -> String {
    let drafter = try GGUFModelInfo.loadMTPDrafter(from: url)
    return try await drafter.perform { draft in
      let target = try await LLMModelFactory.shared.load(
        from: url, using: #huggingFaceTokenizerLoader())
      let input = try await target.processor.prepare(input: UserInput(chat: [.user("ABC")]))
      expect(input.text.tokens.asArray(Int.self)) == [36, 37, 38]
      let count = 6
      var iterator = try MTPSpeculativeTokenIterator(
        input: input,
        mainModel: target.model,
        drafter: draft.model,
        parameters: .init(maxTokens: count, temperature: 0),
        blockSize: 2)
      let tokens = try (0..<count).map { _ in try XCTUnwrap(iterator.next()) }
      expect(iterator.proposedCount) > 0
      expect(tokens.allSatisfy { $0 == 36 || $0 == 37 }) == true
      return target.tokenizer.decode(tokenIds: tokens)
    }
  }

  private func modelWeights() throws -> [String: MLXArray] {
    let settings = """
      {"model_type":"qwen3_5_moe","hidden_size":16,"intermediate_size":32,
       "num_hidden_layers":2,"vocab_size":260,"num_attention_heads":2,
       "num_key_value_heads":1,"head_dim":8,"full_attention_interval":2,
       "rms_norm_eps":1e-6,"max_position_embeddings":512,
       "rope_parameters":{"type":"default","rope_theta":10000000,
         "partial_rotary_factor":0.75,"mrope_section":[1,1,1]},
       "linear_num_key_heads":2,"linear_num_value_heads":4,
       "linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":3,
       "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,
       "shared_expert_intermediate_size":8,"tie_word_embeddings":false}
      """
    let config = try JSONDecoder().decode(Qwen35Configuration.self, from: Data(settings.utf8))
    return try withRandomState(.init(seed: 105)) {
      let model = Qwen35MoEModel(config)
      var weights: [String: MLXArray] = [:]
      for (key, matrix) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 })
      where key.contains(".mlp.switch_mlp.") && key.hasSuffix(".weight") {
        weights[key] = MLXRandom.normal(matrix.shape, type: Float16.self, scale: 0.125)
      }
      expect(weights.count) == 6
      try model.update(parameters: ModuleParameters.unflattened(weights), verify: .noUnusedKeys)
      return Dictionary(
        uniqueKeysWithValues: model.parameters().flattened().map { key, value in
          (String(key.dropFirst("language_model.".count)), value)
        })
    }
  }

  private func checkpoint() throws -> [String: MLXArray] {
    let parameters = try modelWeights()
    func weight(_ name: String) throws -> MLXArray {
      try XCTUnwrap(parameters[name + ".weight"], name)
    }
    var tensors = try recurrentTensors(parameters)
    tensors["token_embd.weight"] = try weight("model.embed_tokens")
    tensors["output_norm.weight"] = try weight("model.norm")
    for block in 0..<2 {
      let layer = "model.layers.\(block)"
      let prefix = "blk.\(block)."
      tensors[prefix + "attn_norm.weight"] = try weight(layer + ".input_layernorm")
      tensors[prefix + "post_attention_norm.weight"] = try weight(
        layer + ".post_attention_layernorm")
      tensors[prefix + "ffn_gate_inp.weight"] = try weight(layer + ".mlp.gate")
      tensors[prefix + "ffn_gate_inp_shexp.weight"] = try weight(layer + ".mlp.shared_expert_gate")
        .reshaped(-1)
      for name in ["gate", "up", "down"] {
        tensors[prefix + "ffn_\(name)_shexp.weight"] = try weight(
          layer + ".mlp.shared_expert.\(name)_proj")
      }
      let experts = layer + ".mlp.switch_mlp."
      tensors[prefix + "ffn_gate_up_exps.weight"] = try concatenated(
        [weight(experts + "gate_proj"), weight(experts + "up_proj")], axis: 1)
      tensors[prefix + "ffn_down_exps.weight"] = try weight(experts + "down_proj")
    }
    for (name, code) in [
      ("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "output"),
      ("q_norm", "q_norm"), ("k_norm", "k_norm"),
    ] {
      tensors["blk.1.attn_\(code).weight"] = try weight("model.layers.1.self_attn.\(name)")
    }
    for (key, value) in tensors where key.hasPrefix("blk.1.") {
      tensors["blk.2." + key.dropFirst("blk.1.".count)] = value
    }
    let prefix = "blk.2.nextn."
    tensors[prefix + "eh_proj.weight"] =
      sin(MLXArray(0..<512).asType(.float32).reshaped(16, 32)) / 8
    tensors[prefix + "enorm.weight"] = MLXArray.ones([16]) * 2
    tensors[prefix + "hnorm.weight"] = MLXArray.ones([16]) * 3
    tensors[prefix + "shared_head_norm.weight"] = MLXArray.ones([16])
    tensors[prefix + "embed_tokens.weight"] = tensors["token_embd.weight"]
    // Opposite output projections select A or B for any nonzero first coordinate.
    var projection = [Float](repeating: 0, count: 260 * 16)
    projection[36 * 16] = 1
    projection[37 * 16] = -1
    tensors["output.weight"] = MLXArray(projection, [260, 16])
    return tensors
  }

  private func recurrentTensors(_ parameters: [String: MLXArray]) throws -> [String: MLXArray] {
    func value(_ name: String) throws -> MLXArray {
      try XCTUnwrap(parameters["model.layers.0.linear_attn." + name], name)
    }
    let heads = [0, 2, 1, 3]
    let order = MLXArray(heads)
    let columns = heads.flatMap { index in (0..<8).map { index * 8 + $0 } }
    let channels = MLXArray(Array(0..<32) + columns.map { 32 + $0 })
    let qkv = take(try value("in_proj_qkv.weight"), channels, axis: 0)
    let gate = take(try value("in_proj_z.weight"), MLXArray(columns), axis: 0)
    let alpha = take(try value("in_proj_a.weight"), order, axis: 0)
    let beta = take(try value("in_proj_b.weight"), order, axis: 0)
    let filter = try value("conv1d.weight").reshaped(64, 3)
    return [
      "blk.0.attn_qkv_gate.weight": concatenated([qkv, gate]),
      "blk.0.ssm_beta_alpha.weight": concatenated([beta, alpha]),
      "blk.0.ssm_out.weight": take(try value("out_proj.weight"), MLXArray(columns), axis: 1),
      "blk.0.ssm_conv1d.weight": take(filter, channels, axis: 0),
      "blk.0.ssm_a": -exp(take(try value("A_log"), order, axis: 0)),
      "blk.0.ssm_dt.bias": take(try value("dt_bias"), order, axis: 0),
      "blk.0.ssm_norm.weight": try value("norm.weight"),
    ]
  }

  private struct FixtureWriter {
    private var header = Data("GGUF".utf8)
    private let alignment = 32

    private mutating func put<Value: FixedWidthInteger>(_ value: Value) {
      withUnsafeBytes(of: value.littleEndian) { header.append(contentsOf: $0) }
    }

    private mutating func put(_ value: String) {
      put(UInt64(value.utf8.count))
      header.append(contentsOf: value.utf8)
    }

    private mutating func beginArray(_ name: String, type: UInt32, count: Int) {
      put(name)
      put(UInt32(9))
      put(type)
      put(UInt64(count))
    }

    private mutating func metadata() {
      let strings = [
        "general.architecture": "qwen35moe", "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen35", "tokenizer.chat_template": "{{ messages[0]['content'] }}",
      ]
      let numbers: [String: UInt32] = [
        "context_length": 512, "embedding_length": 16, "block_count": 3,
        "nextn_predict_layers": 1, "full_attention_interval": 2,
        "attention.head_count": 2, "attention.head_count_kv": 1, "attention.key_length": 8,
        "attention.value_length": 8, "rope.dimension_count": 6, "ssm.group_count": 2,
        "ssm.time_step_rank": 4, "ssm.state_size": 8, "ssm.inner_size": 32, "ssm.conv_kernel": 3,
        "expert_count": 4, "expert_used_count": 2, "expert_feed_forward_length": 8,
        "expert_shared_feed_forward_length": 8,
      ]
      let floats: [String: Float] = [
        "rope.freq_base": 10_000_000, "attention.layer_norm_rms_epsilon": 1e-6,
      ]
      // Five arrays encode the recurrent layers, rotary sections and tokenizer. The EOS ID is scalar.
      put(UInt64(strings.count + numbers.count + floats.count + 6))
      for (key, value) in strings.sorted(by: { $0.key < $1.key }) {
        put(key)
        put(UInt32(8))
        put(value)
      }
      for (key, value) in numbers.sorted(by: { $0.key < $1.key }) {
        put("qwen35moe." + key)
        put(UInt32(4))
        put(value)
      }
      for (key, value) in floats.sorted(by: { $0.key < $1.key }) {
        put("qwen35moe." + key)
        put(UInt32(6))
        put(value.bitPattern)
      }
      beginArray("qwen35moe.attention.recurrent_layers", type: 7, count: 3)
      header.append(contentsOf: [1, 0, 0])
      beginArray("qwen35moe.rope.dimension_sections", type: 4, count: 4)
      for section: UInt32 in [1, 1, 1, 0] { put(section) }
      tokenizer()
    }

    private mutating func tokenizer() {
      let scalars = Array(33...126) + Array(161...172) + Array(174...323)
      let vocabulary =
        ["<eos>", "ab", "abc", "<unused>"]
        + scalars.compactMap(Unicode.Scalar.init).map(String.init)
      put("tokenizer.ggml.eos_token_id")
      put(UInt32(4))
      put(UInt32(0))
      beginArray("tokenizer.ggml.tokens", type: 8, count: vocabulary.count)
      for token in vocabulary { put(token) }
      beginArray("tokenizer.ggml.merges", type: 8, count: 1)
      put("a b")
      beginArray("tokenizer.ggml.token_type", type: 5, count: vocabulary.count)
      for index in vocabulary.indices { put(Int32(index == 0 ? 3 : 1)) }
    }

    mutating func encode(_ tensors: [String: MLXArray]) -> Data {
      put(UInt32(3))
      put(UInt64(tensors.count))
      metadata()
      var payload = Data()
      for (name, array) in tensors.sorted(by: { $0.key < $1.key }) {
        put(name)
        put(UInt32(array.ndim))
        for dimension in array.shape.reversed() { put(UInt64(dimension)) }
        let type: UInt32
        switch array.dtype {
        case .float16: type = 1
        case .bfloat16: type = 30
        default: type = 0
        }
        put(type)
        while !payload.count.isMultiple(of: alignment) { payload.append(0) }
        put(UInt64(payload.count))
        let wire = type == 0 ? array.asType(.float32) : array
        payload.append(wire.asData(access: .copy).data)
      }
      while !header.count.isMultiple(of: alignment) { header.append(0) }
      return header + payload
    }
  }
}
