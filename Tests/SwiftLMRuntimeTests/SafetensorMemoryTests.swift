//
//  SafetensorMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class SafetensorMemoryTests: XCTestCase {
  private func directory() throws -> URL {
    let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: path, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: path) }
    return path
  }

  private func write(_ json: String, bytes: Int, to file: URL) throws {
    let header = Data(json.utf8)
    let prefix = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    try (prefix + header + Data(count: bytes)).write(to: file)
  }

  func testIndexedShardsExcludeOtherWeightsAndMetadata() throws {
    let path = try directory()
    let index = """
      {"weight_map":{"a":"first.safetensors","b":"./second.safetensors","c":"second.safetensors",
       "empty":"second.safetensors"}}
      """
    try Data(index.utf8).write(to: path.appendingPathComponent("model.safetensors.index.json"))
    try write(
      #"{"__metadata__":{"format":"mlx"},"a":{"data_offsets":[0,8]}}"#,
      bytes: 8,
      to: path.appendingPathComponent("first.safetensors"))
    try write(
      """
      {"c":{"data_offsets":[4,10]},"empty":{"shape":[0,2],"data_offsets":[4,4]},
       "b":{"data_offsets":[0,4]}}
      """,
      bytes: 10,
      to: path.appendingPathComponent("second.safetensors"))
    try Data().write(to: path.appendingPathComponent("model.safetensors"))
    let sizes = try ChatMemoryEstimate.safetensorSizes(in: path)
    expect(sizes) == ["a": 8, "b": 4, "c": 6, "empty": 0]
  }

  func testStaleIndexSelectsConventionalShardsAndRejectsDuplicateTensors() throws {
    let path = try directory()
    let index = #"{"weight_map":{"a":"missing.safetensors"}}"#
    try Data(index.utf8).write(to: path.appendingPathComponent("model.safetensors.index.json"))
    try Data().write(to: path.appendingPathComponent("mtp.safetensors"))
    try write(
      #"{"a":{"data_offsets":[0,2]}}"#,
      bytes: 2,
      to: path.appendingPathComponent("weights.safetensors"))
    expect(try ChatMemoryEstimate.safetensorSizes(in: path)) == ["a": 2]
    let shard = #"{"b":{"data_offsets":[0,4]}}"#
    try write(shard, bytes: 4, to: path.appendingPathComponent("model-1.safetensors"))
    expect(try ChatMemoryEstimate.safetensorSizes(in: path)) == ["b": 4]
    try write(shard, bytes: 4, to: path.appendingPathComponent("model-2.safetensors"))
    expect(try ChatMemoryEstimate.safetensorSizes(in: path)).to(throwError())
  }

  func testFusedProjectionUsesOneAllocationPerWeightScaleAndBias() throws {
    var sizes: [String: Int64] = [:]
    for (name, rows) in ["qkv": 6_144, "z": 2_048, "b": 16, "a": 16] {
      let key = "language_model.model.layers.0.linear_attn.in_proj_" + name
      sizes[key + ".weight"] = Int64(rows) * 1_024
      sizes[key + ".scales"] = Int64(rows) * 32
      sizes[key + ".biases"] = Int64(rows) * 32
    }
    // Metal rounds the fused matrix to 10 MiB and each auxiliary buffer to 320 KiB.
    let bytes = try ChatMemoryEstimate.qwenWeightBytes(sizes, pageSize: 16_384)
    expect(bytes) == 10_485_760 + 2 * 327_680
  }

  func testOrdinaryVisionReservesWeightsOnceAndOneImageWorkspacePerSlot() throws {
    let path = try directory()
    try write(
      #"{"projection.weight":{"data_offsets":[0,33000]}}"#,
      bytes: 33_000,
      to: path.appendingPathComponent("model.safetensors"))
    let model = ModelDescriptor(
      id: "vision",
      displayName: "Vision",
      path: path.path,
      sizeBytes: 34_000,
      capabilities: ModelCapabilities(vision: true))
    let metadata = Data(
      """
      {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":16,
      "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
      "vocab_size":64,"intermediate_size":32,"full_attention_interval":1,"dtype":"float16"},
      "vision_config":{"patch_size":2,"spatial_merge_size":2,"temporal_patch_size":2,
      "hidden_size":64,"num_heads":1,"intermediate_size":128,"out_hidden_size":16}}
      """.utf8)
    func estimate(_ parallel: Int, languageOnly: Bool = false) throws -> ChatMemoryEstimate {
      let config = ModelLoadConfig(
        contextLength: 64, chat: .init(languageOnly: languageOnly, parallel: parallel))
      return try ChatMemoryEstimate.estimateMLX(
        model: model, config: config, metadata: metadata, draftMetadata: nil)
    }
    let text = try estimate(2, languageOnly: true)
    let single = try estimate(1)
    let pair = try estimate(2)
    let image: Int64 = 256 * (2 * 2 * 3 * 2 * 4 + 64 * 2 * 5)
    let padding: Int64 = 65_536 - 34_000
    expect(single.allocatorPaddingBytes) == padding
    expect(pair.allocatorPaddingBytes) == padding
    expect(single.prefillBytes) == image
    expect(pair.prefillBytes) == 2 * image
    expect(pair.totalBytes - text.totalBytes) == padding + 2 * image - text.prefillBytes

    let automatic = try ChatMemoryEstimate.estimateMLX(
      model: model, config: .default, metadata: metadata, draftMetadata: nil)
    expect(automatic.contextLength) == nil
    expect(automatic.isLowerBound) == true
    // With 1,280 positions, the unfused text attention needs more space than the encoder.
    let matrices: Int64 = 512 * 1_280 * (3 * 2 * 2 + 1)
    let inputAndProjections: Int64 = 512 * (16 * 2 + 8 * 3 * 2 * 2)
    let pixelsAndEmbeddings: Int64 = 1_280 * (4 * 2 * 2 * 3 * 2 * 4 + 16 * 2)
    expect(automatic.prefillBytes) == matrices + inputAndProjections + pixelsAndEmbeddings
  }

  func testRejectsTruncatedAndOverlappingWeights() throws {
    let path = try directory()
    let file = path.appendingPathComponent("model.safetensors")
    try Data([1]).write(to: file)
    expect(try ChatMemoryEstimate.safetensorSizes(in: path)).to(throwError())
    for json in [
      #"{"a":{"data_offsets":[0,5]}}"#,
      #"{"a":{"data_offsets":[0,4]},"b":{"shape":[1],"data_offsets":[4,4]}}"#,
      #"{"a":{"data_offsets":[0,3]}}"#,
      #"{"a":{"data_offsets":[0,3]},"b":{"data_offsets":[2,4]}}"#,
      #"{"a":{"data_offsets":[-1,4]}}"#,
    ] {
      try write(json, bytes: 4, to: file)
      expect(try ChatMemoryEstimate.safetensorSizes(in: path)).to(throwError())
    }
  }

  func testInklingAdmissionChargesBothAttentionGeometriesAndFourConvolutions() throws {
    let path = try directory()
    let model = ModelDescriptor(id: "inkling", displayName: "Inkling", path: path.path)
    let processor = path.appendingPathComponent("processor_config.json")
    try Data(inklingProcessorMetadata.utf8).write(to: processor)
    try write(
      """
      {"model.llm.embed.weight":{"dtype":"F32","data_offsets":[0,4]},
       "model.visual.layers.linear_0.weight":{"dtype":"F32","data_offsets":[4,8]},
       "model.audio.encoder.weight":{"dtype":"F32","data_offsets":[8,12]}}
      """,
      bytes: 12,
      to: path.appendingPathComponent("model.safetensors"))
    func estimate(_ source: String, context: Int = 16) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimateMLX(
        model: model,
        config: ModelLoadConfig(contextLength: context),
        metadata: Data(source.utf8),
        draftMetadata: nil)
    }
    let result = try estimate(inklingMetadata)
    let attention: Int64 = 256 * (2 + 4) * 2 * 4
    let convolution: Int64 = ((2 + 4) + (4 + 4)) * 2 * 2 * 4
    expect(result.cacheBytes) == attention + convolution
    expect(result.modelBytes) == 12
    expect(result.contextLength) == 16
    expect(result.prefillBytes) > result.decodeBytes
    expect(try estimate(self.inklingMetadata, context: 33)).to(throwError())
    expect(try estimate(self.packedInklingMetadata)).to(throwError())
  }

  func testInklingCatalogRequiresBothMediaTokensAndSupportedLayout() throws {
    let path = try directory()
    let config = path.appendingPathComponent("config.json")
    try Data(inklingMetadata.utf8).write(to: config)
    let processor = path.appendingPathComponent("processor_config.json")
    try Data(inklingProcessorMetadata.utf8).write(to: processor)
    let tokenizer = path.appendingPathComponent("tokenizer.json")
    func capabilities() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(modelDir: path.path, kind: .chat, fileManager: .default)
    }
    try Data(#"{"added_tokens":[{"id":8,"content":"<image>","special":true}]}"#.utf8)
      .write(to: tokenizer)
    expect(capabilities()) == ModelCapabilities(text: false)
    try Data(
      """
      {"added_tokens":[{"id":8,"content":"<image>","special":true},
       {"id":9,"content":"<audio>","special":true}]}
      """.utf8
    ).write(to: tokenizer)
    expect(capabilities()) == ModelCapabilities(vision: true, audio: true)
    try Data(packedInklingMetadata.utf8).write(to: config)
    expect(capabilities()) == ModelCapabilities(text: false)
  }

  private let inklingMetadata = """
    {"model_type":"inkling_mm_model","architectures":["InklingForConditionalGeneration"],
     "image_token_id":8,"audio_token_id":9,"text_config":{"hidden_size":4,"vocab_size":12,"num_hidden_layers":2,
     "layer_types":["full_attention","hybrid_sliding"],"mlp_layer_types":["dense","dense"],
     "max_position_embeddings":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":2,
     "swa_num_attention_heads":2,"swa_num_key_value_heads":2,"swa_head_dim":2,
     "d_rel":2,"rel_extent":3,"sliding_window_size":3,"sconv_kernel_size":3,
     "dense_intermediate_size":6,"log_scaling_alpha":0.2,
     "rms_norm_eps":0.000001,"use_embed_norm":true,"tie_word_embeddings":false,
     "logits_mup_width_multiplier":1.25},
     "vision_config":{"patch_size":2,"temporal_patch_size":2,"num_channels":3,"n_layers":2},
     "audio_config":{"n_mel_bins":3,"mel_vocab_size":16}}
    """

  private let inklingProcessorMetadata = """
    {"processor_class":"InklingProcessor","image_token":"<image>","audio_token":"<audio>",
     "image_processor":{"image_mean":[0.25,0.5,0.75],"image_std":[0.25,0.25,0.5]},
     "feature_extractor":{"feature_size":3,"sampling_rate":16000}}
    """

  private var packedInklingMetadata: String {
    inklingMetadata.replacingOccurrences(
      of: #""audio_config":"#,
      with:
        #""quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"},"audio_config":"#)
  }
}
