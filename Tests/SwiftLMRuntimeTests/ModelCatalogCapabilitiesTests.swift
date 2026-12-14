//
//  ModelCatalogCapabilitiesTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-09.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import SwiftLMCore
@testable import SwiftLMRuntime

final class ModelCatalogCapabilitiesTests: XCTestCase {
  private var tempDir: URL!

  override func setUp() {
    super.setUp()
    tempDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("lmd-capabilities-test-\(UUID().uuidString)")
    // swiftlint:disable:next force_try
    try! FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
  }

  override func tearDown() {
    try? FileManager.default.removeItem(at: tempDir)
    super.tearDown()
  }

  func testQwen25VLStructuredMetadataAdvertisesVideo() throws {
    try write(
      filename: "config.json",
      json: qwen25VLConfig(videoToken: true)
    )
    try write(
      filename: "preprocessor_config.json",
      json: qwen25VLProcessorConfig()
    )

    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: tempDir.path,
      kind: .chat,
      fileManager: .default
    )

    expect(capabilities)
      == ModelCapabilities(text: true, vision: true, video: true, videoSamplingFPS: 2.0)
  }

  func testQwen25VLWithoutVideoTokenAdvertisesVisionOnly() throws {
    try write(
      filename: "config.json",
      json: qwen25VLConfig(videoToken: false)
    )

    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: tempDir.path,
      kind: .chat,
      fileManager: .default
    )

    expect(capabilities) == ModelCapabilities(text: true, vision: true, video: false)
  }

  func testQwen4MoERequiresTheVisionTowerAndVideoProcessor() throws {
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(
        modelDir: tempDir.path, kind: .chat, fileManager: .default)
    }
    let config = """
      {
        "model_type": "qwen4_moe",
        "vision_config": {"model_type": "qwen4_moe_vision"},
        "vision_start_token_id": 248054,
        "image_token_id": 248056,
        "video_token_id": 248057
      }
      """
    try write(filename: "config.json", json: config)
    expect(capabilities()) == .textOnly
    try write(
      filename: "preprocessor_config.json",
      json: """
        {"image_processor_type": "Qwen2VLImageProcessorFast", "temporal_patch_size": 2}
        """
    )
    expect(capabilities())
      == ModelCapabilities(text: true, vision: true, video: true, videoSamplingFPS: 2.0)
    let textConfig = """
      {
        "model_type": "qwen4_moe",
        "vision_start_token_id": 248054,
        "image_token_id": 248056,
        "video_token_id": 248057
      }
      """
    try write(filename: "config.json", json: textConfig)
    expect(capabilities()) == .textOnly
  }

  func testDeepseekOCRDistinguishesTheSharedVisionFamilyAndRejectsMismatchedProcessors() throws {
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(
        modelDir: tempDir.path, kind: .chat, fileManager: .default)
    }
    let model = """
      {"model_type":"deepseekocr","architectures":["DeepseekOCRForCausalLM"],
       "tile_tag":"2D","global_view_pos":"head","image_token_index":500,
       "bos_token_id":0,"eos_token_id":1,"candidate_resolutions":[[128,128]],
       "language_config":{"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,
         "num_key_value_heads":2,"intermediate_size":32,"vocab_size":512,"bos_token_id":0,
         "eos_token_id":1,"max_position_embeddings":512,"first_k_dense_replace":1,
         "n_routed_experts":4,"n_shared_experts":1,"num_experts_per_tok":2,
         "moe_intermediate_size":8,"topk_method":"greedy","use_mla":false,
         "kv_lora_rank":null,"q_lora_rank":null,"qk_rope_head_dim":0,"qk_nope_head_dim":0,"v_head_dim":0},
       "vision_config":{"model_type":"vision","model_name":"deeplip_b_l","image_size":128,
         "width":{"sam_vit_b":{"width":8,"layers":2,"heads":2,"window_size":4,"prompt_embed_dim":8,
           "global_attn_indexes":[1],"downsample_channels":[8,8]},
           "clip-l-14-224":{"width":8,"layers":1,"heads":2,"image_size":28,"patch_size":14}}},
       "projector_config":{"projector_type":"linear","input_dim":16,"n_embed":16}}
      """
    let processor = """
      {"processor_class":"DeepseekVLV2Processor","candidate_resolutions":[[128,128]],
       "image_token":"<image>","patch_size":16,"downsample_ratio":4,"normalize":true,
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}
      """
    let images = ModelCapabilities(text: true, vision: true, video: false)
    try write(filename: "preprocessor_config.json", json: processor)
    try write(filename: "config.json", json: model)
    expect(capabilities()) == images
    let tokenizer = #"{"added_tokens":[{"id":500,"content":"<image>"}]}"#
    try write(filename: "tokenizer.json", json: tokenizer)
    let wrongMarker = model.replacingOccurrences(of: "500", with: "499")
    try write(filename: "config.json", json: wrongMarker)
    expect(capabilities()) == .textOnly
    let shared = model.replacingOccurrences(of: "deepseekocr", with: "deepseek_vl_v2")
    try write(filename: "config.json", json: shared)
    expect(capabilities()) == images
    let other = shared.replacingOccurrences(
      of: "DeepseekOCRForCausalLM", with: "DeepseekVLV2ForCausalLM")
    try write(filename: "config.json", json: other)
    expect(capabilities()) == .textOnly
    try write(filename: "config.json", json: model)
    let mismatch = processor.replacingOccurrences(of: "[128,128]", with: "[256,256]")
    try write(filename: "preprocessor_config.json", json: mismatch)
    expect(capabilities()) == .textOnly
  }

  func testDotsOcrChecksPatchSizeWhenTheProcessorDeclaresQwen() throws {
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(
        modelDir: tempDir.path, kind: .chat, fileManager: .default)
    }
    let model = """
      {"model_type":"dots_ocr","image_token_id":500,"eos_token_id":2,
       "hidden_size":32,"intermediate_size":48,"num_hidden_layers":2,
       "num_attention_heads":2,"num_key_value_heads":1,"vocab_size":512,
       "tie_word_embeddings":false,"attention_bias":true,"rms_norm_eps":0.000001,
       "vision_config":{"embed_dim":16,"hidden_size":32,"intermediate_size":24,
       "num_hidden_layers":1,"num_attention_heads":2,"patch_size":4}}
      """
    let processor = """
      {"processor_class":"Qwen2_5_VLProcessor","image_processor_type":"Qwen2VLImageProcessor",
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"merge_size":2,"patch_size":4,
       "temporal_patch_size":1,"min_pixels":64,"max_pixels":4096}
      """
    try write(filename: "config.json", json: model)
    try write(filename: "processor_config.json", json: processor)
    expect(capabilities()) == ModelCapabilities(text: true, vision: true, video: false)
    let mismatch = processor.replacingOccurrences(of: #""patch_size":4"#, with: #""patch_size":8"#)
    try write(filename: "preprocessor_config.json", json: mismatch)
    expect(capabilities()) == .textOnly
  }

  func testGlmOcrUsesTheSelectedProcessorAndAdvertisesImagesOnly() throws {
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(
        modelDir: tempDir.path, kind: .chat, fileManager: .default)
    }
    let model = glmOcrModel()
    let processor = glmOcrProcessor()
    let images = ModelCapabilities(text: true, vision: true, video: false)
    try write(filename: "config.json", json: model)
    try write(filename: "tokenizer_config.json", json: processor)
    expect(capabilities()) == .textOnly
    try write(filename: "processor_config.json", json: processor)
    expect(capabilities()) == images
    try write(
      filename: "preprocessor_config.json",
      json: processor.replacingOccurrences(of: "Glm46VProcessor", with: "Qwen2VLProcessor"))
    expect(capabilities()) == .textOnly
    try write(
      filename: "preprocessor_config.json", json: #"{"processor_class":"Glm46VProcessor"}"#)
    expect(capabilities()) == .textOnly
    try write(filename: "preprocessor_config.json", json: processor)
    expect(capabilities()) == images
    try write(
      filename: "config.json", json: model.replacingOccurrences(of: "glm_ocr", with: "glm4v"))
    expect(capabilities()) == .textOnly
    try write(filename: "config.json", json: #"{"model_type":"glm_ocr"}"#)
    expect(capabilities()) == .textOnly
  }

  func testEmbeddingKindRemainsTextOnlyEvenWithVideoMetadata() throws {
    try write(
      filename: "config.json",
      json: qwen25VLConfig(videoToken: true)
    )
    try write(
      filename: "preprocessor_config.json",
      json: qwen25VLProcessorConfig()
    )

    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: tempDir.path,
      kind: .embedding,
      fileManager: .default
    )

    expect(capabilities) == .textOnly
  }

  func testQwen25VLDeclaresTwoFPSSamplingRate() throws {
    try write(
      filename: "config.json",
      json: qwen25VLConfig(videoToken: true)
    )
    try write(
      filename: "preprocessor_config.json",
      json: qwen25VLProcessorConfig()
    )

    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: tempDir.path,
      kind: .chat,
      fileManager: .default
    )

    expect(capabilities.videoSamplingFPS) == 2.0
  }

  func testCatalogAttachesDetectedCapabilitiesToDescriptor() throws {
    let publisherDir = tempDir.appendingPathComponent("mlx-community")
    let modelDir = publisherDir.appendingPathComponent("Qwen2.5-VL")
    try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
    try write(
      filename: "config.json",
      directory: modelDir,
      json: qwen25VLConfig(videoToken: true)
    )
    try write(
      filename: "preprocessor_config.json",
      directory: modelDir,
      json: qwen25VLProcessorConfig()
    )
    // `allModels` lists only directories that carry weight files, so a config
    // without weights is skipped as a partial download. Write a placeholder
    // weight so the catalog surfaces this model and its detected capabilities.
    try write(filename: "model.safetensors", directory: modelDir, json: "")

    let root = modelDir.deletingLastPathComponent().deletingLastPathComponent()
    let models = ModelCatalog(roots: [root.path]).allModels()

    expect(models.first?.capabilities)
      == ModelCapabilities(text: true, vision: true, video: true, videoSamplingFPS: 2.0)
  }

  private func write(filename: String, directory: URL? = nil, json: String) throws {
    let file = (directory ?? tempDir).appendingPathComponent(filename)
    try json.write(to: file, atomically: true, encoding: .utf8)
  }

  private func glmOcrModel() -> String {
    """
    {
      "model_type": "glm_ocr",
      "video_token_id": 59281,
      "text_config": {
        "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "vocab_size": 59392, "rope_parameters": {"mrope_section": [4, 2, 2]}
      },
      "vision_config": {
        "depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
        "patch_size": 14, "out_hidden_size": 64, "spatial_merge_size": 2,
        "temporal_patch_size": 2
      }
    }
    """
  }

  private func glmOcrProcessor() -> String {
    """
    {
      "processor_class": "Glm46VProcessor",
      "image_mean": [0.48145466, 0.4578275, 0.40821073],
      "image_std": [0.26862954, 0.26130258, 0.27577711],
      "merge_size": 2, "patch_size": 14, "temporal_patch_size": 2,
      "size": {"shortest_edge": 12544, "longest_edge": 9633792}
    }
    """
  }

  private func qwen25VLConfig(videoToken: Bool) -> String {
    if videoToken {
      return """
        {
          "model_type": "qwen2_5_vl",
          "vision_config": {"hidden_size": 1280},
          "image_token_id": 151655,
          "video_token_id": 151656
        }
        """
    }
    return """
      {
        "model_type": "qwen2_5_vl",
        "vision_config": {"hidden_size": 1280},
        "image_token_id": 151655
      }
      """
  }

  private func qwen25VLProcessorConfig() -> String {
    """
    {
      "processor_class": "Qwen2_5_VLProcessor",
      "image_processor_type": "Qwen2VLImageProcessor"
    }
    """
  }
}

// MARK: - ModelCatalogCapabilitiesTests

extension ModelCatalogCapabilitiesTests {
  func testDenseGLM4VRequiresCompatibleProcessorAndImageMarkers() throws {
    let model = """
      {"model_type":"glm4v","architectures":["Glm4vForConditionalGeneration"],
       "image_token_id":500,"video_token_id":501,"image_start_token_id":502,"image_end_token_id":503,
       "text_config":{"model_type":"glm4v_text","hidden_size":32,"intermediate_size":64,
         "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":512,
         "rms_norm_eps":0.00001,"attention_bias":true,"hidden_act":"silu","max_position_embeddings":128,
         "eos_token_id":[2,3],"rope_parameters":{"rope_type":"default","rope_theta":500000,
           "partial_rotary_factor":0.5,"mrope_section":[2,1,1]}},
       "vision_config":{"model_type":"glm4v_vision","hidden_size":16,"depth":1,"num_heads":2,
         "attention_bias":false,"hidden_act":"silu","rms_norm_eps":0.00001,"image_size":28,
         "intermediate_size":48,"out_hidden_size":32,"patch_size":14,
         "spatial_merge_size":2,"temporal_patch_size":2}}
      """
    let processor = """
      {"processor_class":"Glm46VProcessor","image_processor_type":"Glm46VImageProcessor",
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"merge_size":2,
       "patch_size":14,"temporal_patch_size":2,"size":{"shortest_edge":1568,"longest_edge":12544}}
      """
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(
        modelDir: tempDir.path, kind: .chat, fileManager: .default)
    }
    try write(filename: "config.json", json: model)
    try write(filename: "preprocessor_config.json", json: processor)
    expect(capabilities()) == ModelCapabilities(text: true, vision: true, video: false)
    try write(
      filename: "tokenizer_config.json",
      json: #"{"added_tokens_decoder":{"503":{"content":"<|begin_of_image|>"}}}"#)
    expect(capabilities()) == .textOnly
    try write(
      filename: "tokenizer_config.json",
      json: #"{"added_tokens_decoder":{"502":{"content":"<|begin_of_image|>"}}}"#)
    expect(capabilities()) == ModelCapabilities(text: true, vision: true, video: false)
    let other = processor.replacingOccurrences(of: "Glm46VProcessor", with: "Glm4vProcessor")
    try write(filename: "preprocessor_config.json", json: other)
    expect(capabilities()) == .textOnly
  }
}
