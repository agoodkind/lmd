//
//  Qwen4VisionTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import CoreMedia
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

  func testVideoKeepsSampleTimesAndUsesQwenImagePixels() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let settings = """
        {"image_processor_type":"Qwen2VLImageProcessorFast",
         "image_mean":[0.5,0.4,0.3],"image_std":[0.1,0.2,0.3],
         "patch_size":2,"merge_size":2,"temporal_patch_size":2,"min_pixels":16,"max_pixels":16}
        """
      let data = Data(settings.utf8)
      let tokenizer = VideoTokens()
      let processor = try await VLMProcessorTypeRegistry.shared.createModel(
        configuration: data, processorType: "Qwen4VLProcessor", tokenizer: tokenizer)
      let frames = [1, 2, 7].map { second in
        let color = CIColor(red: CGFloat(second) / 8, green: 0.4, blue: 0.7)
        let image = CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: 8, height: 8))
        return UserInput.VideoFrame(
          image: .ciImage(image), timeStamp: CMTime(value: Int64(second), timescale: 1))
      }
      let input = UserInput(chat: [.user("watch", videos: [.frames(frames)])])
      let result = try await processor.prepare(input: input)
      let video = try XCTUnwrap(result.video)
      let config = try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: data)
      let reference = Qwen3VLProcessor(config, tokenizer: tokenizer)
      let (pixels, _) = try reference.preprocess(
        images: frames.map { try $0.image.asCIImage() }, processing: input.processing)
      expect(video.frames?.map(\.t)) == [1, 1]
      expect(video.pixels.shape) == pixels.shape
      expect(arrayEqual(video.pixels, pixels).item(Bool.self)) == true
      expect(result.text.tokens.asArray(Int.self)) == [3, 0, 1, 2, 4, 0, 1, 2]
    }
  }

  private struct VideoTokens: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    let vocabulary = [
      "<|vision_start|>", "<|video_pad|>", "<|vision_end|>", "<1.5 seconds>", "<7.0 seconds>",
    ]

    func convertTokenToId(_ token: String) -> Int? { vocabulary.firstIndex(of: token) }
    func convertIdToToken(_ id: Int) -> String? { vocabulary[id] }
    func encode(text: String, addSpecialTokens _: Bool) -> [Int] {
      [text].compactMap(convertTokenToId)
    }
    func decode(tokenIds: [Int], skipSpecialTokens _: Bool) -> String {
      tokenIds.compactMap(convertIdToToken).joined()
    }
    func applyChatTemplate(
      messages: [MLXLMCommon.Message],
      tools _: [MLXLMCommon.ToolSpec]?,
      additionalContext _: MLXLMCommon.Message?
    ) throws -> [Int] {
      guard let parts = messages.first?["content"] as? [[String: String]],
        parts.first?["type"] == "video"
      else { throw MLXLMCommon.TokenizerError.missingChatTemplate }
      return [0, 1, 2]
    }
  }

  func testQwen4LoadsTextAndFlattenedVisionWeights() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let flashNext =
        metadata
        .replacingOccurrences(of: "qwen4_moe", with: "qwen4_exp")
        .replacingOccurrences(
          of: #""image_token_id":60"#,
          with: #""image_token_id":60,"architectures":["Qwen4ExpForConditionalGeneration"]"#)
      for (type, config) in [("qwen4_exp", flashNext), ("qwen4_moe", metadata)] {
        try await checkFlattenedWeights(type: type, config: config)
      }
    }
  }

  private func checkFlattenedWeights(type: String, config: String) async throws {
    let model = try await VLMTypeRegistry.shared.createModel(
      configuration: Data(config.utf8), modelType: type)
    let embeddings = MLXArray.ones([64, 32])
    let patches = MLXArray(0..<(16 * 24)).reshaped(16, 24).asType(.float32)
    let weights = [
      "model.language_model.embed_tokens.weight": embeddings,
      "model.visual.patch_embed.proj.weight": patches,
    ]
    let checkpoint = try model.prepareCheckpoint(.init(weights: weights))
    try model.update(
      parameters: .unflattened(checkpoint.weights), verify: [.noUnusedKeys, .shapeMismatch])
    let loaded = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    let text = try XCTUnwrap(loaded["model.embed_tokens.weight"])
    let vision = try XCTUnwrap(loaded["vision_tower.patch_embed.proj.weight"])
    let expected = patches.reshaped(16, 3, 2, 2, 2).transposed(0, 2, 3, 4, 1)
    expect(arrayEqual(text, embeddings).item(Bool.self)) == true
    expect(arrayEqual(vision, expected).item(Bool.self)) == true
  }

  func testRegisteredModelUsesImageFeatures() async throws {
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
    }
  }
}
