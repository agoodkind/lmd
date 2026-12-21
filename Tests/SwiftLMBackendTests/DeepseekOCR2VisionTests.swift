//
//  DeepseekOCR2VisionTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Nimble
import XCTest

@testable import LMDModels

final class DeepseekOCR2VisionTests: XCTestCase {
  private let metadata = """
    {"model_type":"deepseek_vl_v2","architectures":["DeepseekOCR2ForCausalLM"],
     "tile_tag":"2D","image_token_index":500,"candidate_resolutions":[[128,128]],
     "language_config":{"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,
       "num_key_value_heads":2,"intermediate_size":32,"vocab_size":512,"bos_token_id":0,
       "eos_token_id":1,"max_position_embeddings":512,"first_k_dense_replace":1,
       "n_routed_experts":4,"n_shared_experts":1,"num_experts_per_tok":2,
       "moe_intermediate_size":8,"topk_method":"greedy","use_mla":false,
       "kv_lora_rank":null,"q_lora_rank":null,"qk_rope_head_dim":0,"qk_nope_head_dim":0,"v_head_dim":0},
     "vision_config":{"model_type":"vision","model_name":"deepencoderv2","image_size":128,
       "width":{"sam_vit_b":{"width":8,"layers":2,"heads":2,"window_size":4,"prompt_embed_dim":8,
         "global_attn_indexes":[1],"downsample_channels":[8,1024]},
         "qwen2-0-5b":{"dim":8,"layers":1,"heads":2,"kv_heads":1,"intermediate_size":16}}},
     "projector_config":{"model_type":"mlp_projector","input_dim":8,"n_embed":16}}
    """

  private var localCropMetadata: String {
    metadata
      .replacingOccurrences(of: "[[128,128]]", with: "[[1024,1024]]")
      .replacingOccurrences(of: #""image_size":128"#, with: #""image_size":1024"#)
      .replacingOccurrences(
        of: #""max_position_embeddings":512"#, with: #""max_position_embeddings":1024"#
      )
      .replacingOccurrences(of: #""global_attn_indexes":[1]"#, with: #""global_attn_indexes":[]"#)
  }

  private func configuration(_ source: String) throws -> DeepseekOCR2VisionConfiguration {
    try JSONDecoder().decode(DeepseekOCR2VisionConfiguration.self, from: Data(source.utf8))
  }

  func testFactoryRejectsUnlimitedOCRWindowInDeepSeekOCR2Metadata() async throws {
    await LMDModelTypes.registerDeepseekOCR()
    for (field, replacement) in [
      (
        #""model_type":"deepseek_vl_v2""#,
        #""model_type":"deepseek_vl_v2","sliding_window":128"#
      ),
      (#""language_config":{"#, #""language_config":{"sliding_window_size":128,"#),
    ] {
      let data = Data(metadata.replacingOccurrences(of: field, with: replacement).utf8)
      do {
        _ = try await VLMTypeRegistry.shared.createModel(
          configuration: data, modelType: "deepseek_vl_v2")
        XCTFail("The factory ignored the checkpoint's sliding window.")
      } catch ModelFactoryError.invalidConfiguration(let reason) {
        expect(reason) == "Use a full-attention DeepSeek-OCR checkpoint."
        continue
      }
    }
  }

  func testExportBrokerFixture() throws {
    let environment = ProcessInfo.processInfo.environment
    guard
      let path = environment["LMD_OCR2_FIXTURE_DIR"]
        ?? environment["TEST_RUNNER_LMD_OCR2_FIXTURE_DIR"]
    else { throw XCTSkip("Set LMD_OCR2_FIXTURE_DIR to export the checkpoint and requests.") }
    guard path.hasPrefix("/") else {
      throw CocoaError(.fileWriteInvalidFileName)
    }
    let directory = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
    guard mkdir(directory.path, 0o700) == 0 else {
      throw NSError(
        domain: NSPOSIXErrorDomain,
        code: Int(errno),
        userInfo: [NSFilePathErrorKey: directory.path])
    }
    let modelDirectory = directory.appending(component: "model", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: modelDirectory, withIntermediateDirectories: false)

    let config = try configuration(localCropMetadata)
    try Device.withDefaultDevice(.cpu) {
      let model = withRandomState(MLXRandom.RandomState(seed: 71)) { DeepseekOCR2(config) }
      try writeCheckpoint(
        model,
        metadata: localCropMetadata,
        raw: true,
        directory: modelDirectory,
        pageSize: config.pageSize)
    }
    try writeBrokerTokenizer(config, to: modelDirectory)

    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let imageContext = CIContext(options: [.useSoftwareRenderer: true])
    let wide = CIImage(color: CIColor(red: 0.7, green: 0.3, blue: 0.4))
      .cropped(to: CGRect(x: 0, y: 0, width: 900, height: 400))
    for (name, image) in [("global", page(red: 0.8)), ("local", wide)] {
      let data = try XCTUnwrap(
        imageContext.pngRepresentation(of: image, format: .RGBA8, colorSpace: colorSpace))
      try data.write(
        to: directory.appending(component: "\(name).png"), options: .withoutOverwriting)
      try OCRFixture.request(
        model: modelDirectory.path,
        png: data,
        imageFirst: true,
        crops: false,
        to: directory.appending(component: "\(name)-request.json"))
    }
  }

  private func writeBrokerTokenizer(_ config: DeepseekOCR2VisionConfiguration, to directory: URL)
    throws
  {
    let special = ["<bos>": 0, "<eos>": 1, "<unk>": 2, "<image>": config.imageTokenID]
    let specialIDs = Set(special.values)
    var vocabulary = special
    for id in 0..<config.vocabularySize where !specialIDs.contains(id) {
      if (32...126).contains(id) || id == 10, let scalar = Unicode.Scalar(id) {
        vocabulary[String(scalar)] = id
      } else {
        vocabulary["<fixture_\(id)>"] = id
      }
    }
    try OCRFixture.tokenizer(special: special, vocabulary: vocabulary, directory: directory)
    let settings = """
      {"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<bos>","eos_token":"<eos>","unk_token":"<unk>"}
      """
    try Data(settings.utf8).write(to: directory.appending(component: "tokenizer_config.json"))
  }

  private func writeCheckpoint(
    _ model: DeepseekOCR2, metadata: String, raw: Bool, directory: URL, pageSize: Int = 128
  ) throws {
    let processor = """
      {"processor_class":"DeepseekVLV2Processor","candidate_resolutions":[[\(pageSize),\(pageSize)]],
       "image_token":"<image>","patch_size":16,"downsample_ratio":4,"normalize":true,
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}
      """
    try Data(metadata.utf8).write(to: directory.appendingPathComponent("config.json"))
    try Data(processor.utf8).write(to: directory.appendingPathComponent("processor_config.json"))
    var weights: [String: MLXArray] = [:]
    for (name, value) in model.parameters().flattened() {
      let canonical =
        name.hasPrefix("page_encoder.") ? String(name.dropFirst("page_encoder.".count)) : name
      if canonical == "view_separator" {
        weights[raw ? "model.view_seperator" : canonical] = MLXArray.ones([16]) * 7
      } else if raw {
        writeRawTensor(canonical, value: value, weights: &weights)
      } else {
        weights[canonical] = value
      }
    }
    _ = try model.prepareCheckpoint(.init(weights: weights))
    try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
  }

  private func writeRawTensor(_ name: String, value: MLXArray, weights: inout [String: MLXArray]) {
    let encoder = "vision_model.qwen2_encoder."
    if name.hasPrefix(encoder + "query_") {
      weights["model.qwen2_model." + name.dropFirst(encoder.count) + ".weight"] = value
    } else if name.hasPrefix(encoder) {
      weights["model.qwen2_model.model.model." + name.dropFirst(encoder.count)] = value
    } else if name.hasPrefix("sam_model.") || name.hasPrefix("projector.") {
      let convolution = name.hasPrefix("sam_model.") && name.hasSuffix(".weight") && value.ndim == 4
      weights["model." + name] = convolution ? value.transposed(0, 3, 1, 2) : value
    } else {
      let raw = String(name.dropFirst("language_model.".count))
      if let span = raw.range(of: ".switch_mlp.") {
        for expert in 0..<value.dim(0) {
          let key = "\(raw[..<span.lowerBound]).experts.\(expert).\(raw[span.upperBound...])"
          weights[key] = value[expert]
        }
      } else {
        weights[raw] = value
      }
    }
  }

  private func page(red: CGFloat) -> CIImage {
    CIImage(color: CIColor(red: red, green: 0.4, blue: 0.7))
      .cropped(to: CGRect(x: 7, y: 9, width: 96, height: 64))
  }
}
