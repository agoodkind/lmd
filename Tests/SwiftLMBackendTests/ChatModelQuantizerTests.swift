//
//  ChatModelQuantizerTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Nimble
import XCTest

@testable import SwiftLMBackend

final class ChatModelQuantizerTests: XCTestCase {
  private let configuration = Data(
    """
    {"model_type":"qwen2","hidden_size":64,"num_hidden_layers":1,
     "num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":128,
     "vocab_size":32,"max_position_embeddings":32,"rms_norm_eps":0.00001,
     "rope_theta":10000,"tie_word_embeddings":false,"eos_token_id":0}
    """.utf8)

  private func fixture(configuration: Data, model: any LanguageModel) throws
    -> ChatModelQuantizer.Source
  {
    #if SWIFT_PACKAGE
      let bundle = Bundle.module
    #else
      let bundle = Bundle(for: ChatModelQuantizerTests.self)
    #endif
    let resource = bundle.url(forResource: "GemmaVideoTokenizer", withExtension: nil)
    let tokenizer = try XCTUnwrap(resource)
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try manager.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let source = root.appendingPathComponent("source")
    try manager.copyItem(at: tokenizer, to: source)
    try configuration.write(to: source.appendingPathComponent("config.json"))
    let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    try MLX.save(arrays: weights, url: source.appendingPathComponent("model.safetensors"))
    return try ChatModelQuantizer.Source(
      directory: source, configuration: configuration, tensorTypes: weights.mapValues(\.dtype))
  }

  private func scores(_ directory: URL) async throws -> MLXArray {
    let context = try await LLMModelFactory.shared.load(
      from: directory, using: VideoTokenizerLoader())
    let tokens = context.tokenizer.encode(text: "1234", addSpecialTokens: false)
    expect(tokens) == [8, 9, 10, 11]
    let scores = context.model(MLXArray(tokens, [1, tokens.count]), cache: nil)
    try checkedEval(scores)
    return scores.asType(.float32)
  }

  func testAllFormatsReloadAndRetainTheTokenizerAndModelSignal() async throws {
    try await Device.withDefaultDevice(.cpu) {
      let config = try JSONDecoder().decode(Qwen2Configuration.self, from: configuration)
      let model = withRandomState(.init(seed: 42)) { Qwen2Model(config) }
      let source = try fixture(configuration: configuration, model: model)
      let original = try await scores(source.directory)
      let weights = source.directory.appendingPathComponent("model.safetensors")
      let before = try Data(contentsOf: weights)
      for mode in ["affine", "mxfp4", "mxfp8", "nvfp4"] {
        let output = source.directory.deletingLastPathComponent().appendingPathComponent(mode)
        let quantizer = try ChatModelQuantizer(mode: mode)
        try await quantizer.convert(from: source, to: output)
        let data = try Data(contentsOf: output.appendingPathComponent("config.json"))
        let convertedConfig = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let settings = try XCTUnwrap(convertedConfig.perLayerQuantization?.quantization)
        expect(settings.mode.rawValue) == mode
        expect(settings.bits) == (mode == "mxfp8" ? 8 : 4)
        let sizes = ["affine": 64, "mxfp4": 32, "mxfp8": 32, "nvfp4": 16]
        expect(settings.groupSize) == sizes[mode]
        expect(convertedConfig.effectiveEOSTokenIds) == Set([0])
        let actual = try await scores(output)
        expect(actual.shape) == original.shape
        // The error must be smaller than the signal across the complete vocabulary.
        let delta = actual - original
        let signal = (original * original).sum().item(Float.self)
        expect((delta * delta).sum().item(Float.self)) < signal
        let converted = try Data(contentsOf: output.appendingPathComponent("model.safetensors"))
        expect(converted.count) < before.count
      }
      expect(try Data(contentsOf: weights)) == before
    }
  }

  func testKimiK2ReloadsWithByteRanksAfterQuantization() async throws {
    let data = Data(
      """
      {"model_type":"kimi_k2","architectures":["DeepseekV3ForCausalLM"],
       "vocab_size":513,"hidden_size":64,"intermediate_size":128,"moe_intermediate_size":64,
       "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,
       "norm_topk_prob":true,"routed_scaling_factor":1,"first_k_dense_replace":1,"moe_layer_freq":1,
       "q_lora_rank":64,"kv_lora_rank":64,"qk_rope_head_dim":16,"qk_nope_head_dim":16,
       "v_head_dim":32,"rms_norm_eps":0.00001,"rope_theta":10000,
       "max_position_embeddings":128,"attention_bias":false}
      """.utf8)
    try await Device.withDefaultDevice(.cpu) {
      let config = try JSONDecoder().decode(DeepseekV3Configuration.self, from: data)
      let model = withRandomState(.init(seed: 42)) { DeepseekV3Model(config) }
      let source = try fixture(configuration: data, model: model)
      try FileManager.default.removeItem(
        at: source.directory.appendingPathComponent("tokenizer.json"))
      let tokenizer =
        #"{"tokenizer_class":"TikTokenTokenizer","added_tokens_decoder":{},"chat_template":"{{ messages }}"}"#
      try Data(tokenizer.utf8).write(
        to: source.directory.appendingPathComponent("tokenizer_config.json"))
      var ranks = (UInt8.min...UInt8.max).map { "\(Data([$0]).base64EncodedString()) \($0)" }
      ranks.append("YWI= 256")
      let bytes = Data(ranks.joined(separator: "\n").utf8)
      try bytes.write(to: source.directory.appendingPathComponent("tiktoken.model"))
      let output = source.directory.deletingLastPathComponent().appendingPathComponent("affine")
      try await ChatModelQuantizer(mode: "affine").convert(from: source, to: output)
      let converted = try Data(contentsOf: output.appendingPathComponent("tiktoken.model"))
      expect(converted) == bytes
    }
  }

  func testGLM4KeepsNarrowMultiLinearWeightsAndQuantizesAlignedProjections() async throws {
    let data = Data(
      """
      {"model_type":"glm4_moe_lite","vocab_size":32,"hidden_size":32,
       "intermediate_size":64,"moe_intermediate_size":64,"num_hidden_layers":1,
       "num_attention_heads":2,"num_key_value_heads":2,"routed_scaling_factor":1,
       "kv_lora_rank":128,"q_lora_rank":16,"qk_rope_head_dim":64,"qk_nope_head_dim":64,
       "v_head_dim":32,"norm_topk_prob":true,"n_group":1,"topk_group":1,
       "num_experts_per_tok":1,"first_k_dense_replace":1,"max_position_embeddings":128,
       "rms_norm_eps":1e-6,"rope_theta":10000,"attention_bias":false,
       "partial_rotary_factor":1,"tie_word_embeddings":false,"num_nextn_predict_layers":0}
      """.utf8)
    try await Device.withDefaultDevice(.cpu) {
      let config = try JSONDecoder().decode(GLM4MoELiteConfiguration.self, from: data)
      let model = withRandomState(.init(seed: 42)) { GLM4MoELiteModel(config) }
      let source = try fixture(configuration: data, model: model)
      let output = source.directory.deletingLastPathComponent().appendingPathComponent("affine")
      let quantizer = try ChatModelQuantizer(mode: "affine", groupSize: 128)
      try await quantizer.convert(from: source, to: output)
      let saved = try MLX.loadArrays(url: output.appendingPathComponent("model.safetensors"))
      let prefix = "model.layers.0.self_attn."
      let narrow = try XCTUnwrap(saved[prefix + "embed_q.weight"])
      expect(narrow.shape) == [2, 128, 64]
      expect(narrow.dtype) == .float32
      let scales = try XCTUnwrap(saved[prefix + "unembed_out.scales"])
      expect(scales.shape) == [2, 32, 1]
    }
  }

  func testRejectsUnsupportedGeometryAndAuxiliaryWeights() {
    for (mode, bits, group) in [
      ("affine", 7, 32), ("affine", 4, 0), ("mxfp4", 8, 32), ("mxfp8", 8, 64),
      ("nvfp4", 4, 32), ("unknown", 4, 64),
    ] {
      expect(try ChatModelQuantizer(mode: mode, bits: bits, groupSize: group)).to(throwError())
    }
    let directory = URL(fileURLWithPath: "/model")
    let language = "model.layers.0.self_attn.q_proj.weight"
    for config in [
      #"{"vision_config":{}}"#, #"{"text_config":{"mtp_num_hidden_layers":1}}"#,
      #"{"quantization_config":{"bits":4}}"#,
    ] {
      expect(
        try ChatModelQuantizer.Source(
          directory: directory, configuration: Data(config.utf8), tensorTypes: [language: .float16])
      ).to(throwError())
    }
    let unsupported = [
      "model.visual.blocks.0.weight", "mtp.fc.weight", "language_model.mtp.norm.weight",
      "model.embed_audio.weight", "model.embed_vision.weight", "model.vision_embedder.weight",
      "model.mtp_layers.0.weight", "model.layers.1.self_attn.q_proj.weight",
    ]
    for tensor in unsupported {
      expect(
        try ChatModelQuantizer.Source(
          directory: directory, configuration: self.configuration, tensorTypes: [tensor: .float16])
      ).to(throwError())
    }
    expect(
      try ChatModelQuantizer.Source(
        directory: directory, configuration: self.configuration, tensorTypes: [language: .uint32])
    ).to(throwError())
  }
}
