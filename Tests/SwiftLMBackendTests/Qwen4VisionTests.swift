//
//  Qwen4VisionTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLX
import MLXLMCommon
import MLXVLM
import Nimble
import XCTest

final class Qwen4VisionTests: XCTestCase {
  private let metadata = """
    {"model_type":"qwen4_moe","image_token_id":60,"video_token_id":61,
     "vision_start_token_id":62,"vision_end_token_id":63,
     "vision_config":{"model_type":"qwen4_moe","hidden_size":16,"depth":1,
       "num_heads":2,"intermediate_size":32,"out_hidden_size":32,"num_position_embeddings":4,
       "patch_size":2,"temporal_patch_size":2,"spatial_merge_size":2},
     "text_config":{"model_type":"qwen4_moe_text","hidden_size":32,"num_hidden_layers":2,
       "layer_types":["linear_attention","full_attention"],"vocab_size":64,
       "eos_token_id":0,"rms_norm_eps":1e-6,"tie_word_embeddings":false,
       "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.75,"mrope_section":[1,1,1]},
       "head_dim":8,"num_attention_heads":4,"num_key_value_heads":1,
       "indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":8,
       "indexer_budget":2,"indexer_compress_ratio":2,
       "linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":8,
       "linear_value_head_dim":8,"linear_conv_kernel_dim":3,"output_gate_type":"sigmoid",
       "hc_count":2,"hc_lowrank":4,"num_experts":4,"num_experts_per_tok":2,
       "moe_intermediate_size":32,"shared_expert_intermediate_size":32,"ple_layer_ids":[],
       "ple_embed_dim":8,"ple_conv_kernel_size":2,"ngram_size":3,
       "ngram_vocab_size_base":11,"heads_per_ngram":1}}
    """

  func testRegisteredModelUsesImageFeaturesAndRejectsMissingPatches() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let model = try await withRandomState(MLXRandom.RandomState(seed: 19)) {
        try await VLMTypeRegistry.shared.createModel(
          configuration: Data(metadata.utf8), modelType: "qwen4_moe")
      }
      func scores(_ pixels: MLXArray) throws -> MLXArray {
        let input = LMInput(
          text: .init(tokens: MLXArray([1, 62, 60, 63, 2])),
          image: .init(pixels: pixels, frames: [THW(1, 2, 2)]))
        let result = try model.prepare(
          input,
          cache: model.newCache(parameters: nil),
          state: nil,
          prefill: PrefillParameters(stepSize: 16))
        guard case .logits(let output) = result else {
          throw VLMError.processing("Expected Qwen4 image logits.")
        }
        return output.logits
      }
      let blank = try scores(.zeros([4, 24], type: Float.self))
      let filled = try scores(.ones([4, 24], type: Float.self))
      expect(blank.dim(-1)) == 64
      expect(allClose(blank, filled).item(Bool.self)) == false
      expect(try scores(.ones([3, 24], type: Float.self))).to(throwError())
    }
  }
}
