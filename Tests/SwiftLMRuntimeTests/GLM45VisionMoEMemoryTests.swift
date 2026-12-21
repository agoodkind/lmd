//
//  GLM45VisionMoEMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class GLM45VisionMoEMemoryTests: XCTestCase {
  func testPublishedHeadWidthDeterminesCacheAndRoutedExpertsDetermineWorkspace() throws {
    let eightExperts = try budget(expertsPerToken: 8)
    let fourExperts = try budget(expertsPerToken: 4)
    let cache = try eightExperts.cacheBytes(tokens: 256, bytes: 2)
    expect(cache) == 256 * 46 * 8 * 128 * 2 * 2
    let extraRoutedActivations = 4 * 4_096 * 4
    let denseWidth = 10_944
    let wideExpertWidth = 9 * 1_408
    let extraExpertWorkspace = (wideExpertWidth - denseWidth) * 3 * 4
    let actual = try eightExperts.textWorkspace(rows: 2) - fourExperts.textWorkspace(rows: 2)
    expect(actual) == Int64(2 * (extraRoutedActivations + extraExpertWorkspace))
  }

  private func budget(expertsPerToken: Int) throws -> ChatMemoryEstimate.GLM45VisionMoEBudget {
    let data = Data(
      """
      {"model_type":"glm4v_moe","architectures":["Glm4vMoeForConditionalGeneration"],
       "image_token_id":151363,"video_token_id":151364,"image_start_token_id":151339,
       "image_end_token_id":151340,"video_start_token_id":151341,"video_end_token_id":151342,
       "text_config":{"model_type":"glm4v_moe_text","hidden_size":4096,"intermediate_size":10944,
        "num_hidden_layers":46,"num_attention_heads":96,"num_key_value_heads":8,"head_dim":128,
        "vocab_size":151552,"rms_norm_eps":0.00001,"attention_bias":true,"use_qk_norm":false,
        "hidden_act":"silu","max_position_embeddings":65536,"eos_token_id":[151329,151336,151338],
        "rope_theta":10000,"partial_rotary_factor":0.5,
        "rope_scaling":{"rope_type":"default","mrope_section":[8,12,12]},
        "first_k_dense_replace":1,"moe_intermediate_size":1408,"n_routed_experts":128,
        "n_shared_experts":1,"num_experts_per_tok":\(expertsPerToken),"n_group":1,"topk_group":1,
        "norm_topk_prob":true,"routed_scaling_factor":1.0},
       "vision_config":{"model_type":"glm4v_moe","hidden_size":1536,"depth":24,"num_heads":12,
        "attention_bias":false,"hidden_act":"silu","rms_norm_eps":0.00001,"image_size":336,
        "intermediate_size":10944,"out_hidden_size":4096,"patch_size":14,
        "spatial_merge_size":2,"temporal_patch_size":2}}
      """.utf8)
    let geometry = try JSONDecoder().decode(Glm4VMoEConfiguration.self, from: data)
    return .init(geometry: geometry, imagePixels: 9_633_792, pageSize: 16_384)
  }
}
