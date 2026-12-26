//
//  DeepSeekStreamingTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLX
import MLXLLM
import MLXLMCommon
import Nimble
import XCTest

@testable import SwiftLMBackend

final class DeepSeekStreamingTests: XCTestCase {
  private let metadata = Data(
    """
    {"model_type":"deepseek_v4","architectures":["DeepseekV4ForCausalLM"],
     "hidden_size":16,"vocab_size":32,"num_hidden_layers":1,"compress_ratios":[0],
     "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"qk_rope_head_dim":4,
     "o_groups":2,"q_lora_rank":8,"o_lora_rank":8,"sliding_window":6,"rope_theta":10000,
     "compress_rope_theta":160000,"rope_scaling":{"type":"yarn","factor":16,
     "original_max_position_embeddings":64,"beta_fast":32,"beta_slow":1},
     "index_head_dim":4,"index_n_heads":2,"index_topk":2,"max_position_embeddings":128,
     "hc_mult":2,"hc_sinkhorn_iters":2,"hc_eps":1e-6,"rms_norm_eps":1e-6,
     "attention_bias":false,"tie_word_embeddings":false,"hidden_act":"silu","swiglu_limit":10,
     "moe_intermediate_size":32,"n_routed_experts":2,"n_shared_experts":1,
     "num_experts_per_tok":1,"num_hash_layers":0,"norm_topk_prob":true,
     "scoring_func":"sqrtsoftplus","topk_method":"noaux_tc","routed_scaling_factor":1.5}
    """.utf8)

  private func checkpoint() async throws -> URL {
    let model = try await withRandomState(.init(seed: 42)) {
      try await LLMTypeRegistry.shared.createModel(
        configuration: metadata, modelType: "deepseek_v4")
    }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    try metadata.write(to: directory.appendingPathComponent("config.json"))
    let tensors = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    try MLX.save(arrays: tensors, url: directory.appendingPathComponent("model.safetensors"))
    return directory
  }

  private func load(_ url: URL, stream: Bool) async throws -> DeepseekV4Model {
    #if SWIFT_PACKAGE
      let bundle = Bundle.module
    #else
      let bundle = Bundle(for: DeepSeekStreamingTests.self)
    #endif
    let resource = bundle.url(forResource: "GemmaVideoTokenizer", withExtension: nil)
    let tokenizer = try XCTUnwrap(resource)
    let settings = ModelConfiguration(directory: url).resolved(
      modelDirectory: url, tokenizerDirectory: tokenizer)
    let context =
      if stream {
        try await ExpertModelLoader.load(configuration: settings, using: VideoTokenizerLoader())
      } else {
        try await LLMModelFactory.shared._load(
          configuration: settings, tokenizerLoader: VideoTokenizerLoader())
      }
    return try XCTUnwrap(context.model as? DeepseekV4Model)
  }

  func testOnlyTheStreamedLoadReadsExpertsOnDemand() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let directory = try await checkpoint()
      let streamed = try await load(directory, stream: true)
      let storage = try XCTUnwrap(streamed.expertStreaming)
      expect(storage.metrics().readCount) == 0
      let tokens = MLXArray([1, 2], [1, 2])
      let actual = streamed(tokens, cache: nil)
      try checkedEval(actual)
      try storage.throwIfFailed()
      expect(storage.metrics().readCount) > 0
      let resident = try await load(directory, stream: false)
      expect(resident.expertStreaming == nil) == true
      let reference = resident(tokens, cache: nil)
      expect(allClose(actual, reference, rtol: 1e-5, atol: 1e-5).item(Bool.self)) == true
    }
  }
}
