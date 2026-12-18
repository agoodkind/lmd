//
//  DeepseekOCR2AdmissionTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class DeepseekOCR2AdmissionTests: XCTestCase {
  private let metadata = """
    {"model_type":"deepseekocr_2","architectures":["DeepseekOCR2ForCausalLM"],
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
  private let processor = """
    {"processor_class":"DeepseekVLV2Processor","candidate_resolutions":[[128,128]],
     "image_token":"<image>","patch_size":16,"downsample_ratio":4,"normalize":true,
     "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}
    """

  func testCatalogDistinguishesBothOCR2AliasesFromUnrelatedArchitectures() throws {
    let directory = try fixture(metadata)
    let baseline = descriptor(directory)
    expect(baseline.kind) == .chat
    expect(baseline.capabilities) == ModelCapabilities(vision: true)
    let alias = metadata.replacingOccurrences(of: "deepseekocr_2", with: "deepseek_vl_v2")
    try write(alias, file: "config.json", directory: directory)
    expect(self.descriptor(directory).capabilities) == baseline.capabilities
    let other = alias.replacingOccurrences(
      of: "DeepseekOCR2ForCausalLM", with: "DeepseekVLV2ForCausalLM")
    try write(other, file: "config.json", directory: directory)
    expect(self.descriptor(directory).capabilities) == .textOnly
    try write(alias, file: "config.json", directory: directory)
    let wrongMarker = #"{"added_tokens":[{"id":499,"content":"<image>"}]}"#
    try write(wrongMarker, file: "tokenizer.json", directory: directory)
    expect(self.descriptor(directory).capabilities) == .textOnly
  }

  func testDefaultAdmissionIncludesVisionAndContextAndRejectsTextOnlyLoads() throws {
    let directory = try fixture(metadata)
    let model = descriptor(directory)
    let fallback = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    let shorter = try ChatMemoryEstimate.estimateMLX(
      model: model,
      config: .init(contextLength: 64),
      metadata: Data(metadata.utf8),
      draftMetadata: nil)
    expect(fallback.contextLength) == 512
    expect(fallback.cacheBytes) > shorter.cacheBytes
    expect(fallback.prefillBytes) > fallback.decodeBytes
    expect(fallback.totalBytes) > fallback.modelBytes + fallback.cacheBytes
    expect(
      try ChatMemoryEstimate.estimateMLX(
        model: model,
        config: .init(chat: .init(languageOnly: true)),
        metadata: Data(self.metadata.utf8),
        draftMetadata: nil)
    ).to(throwError())
    let mismatch = processor.replacingOccurrences(of: "[128,128]", with: "[256,256]")
    try write(mismatch, file: "processor_config.json", directory: directory)
    let incompatible = descriptor(directory)
    expect(incompatible.capabilities) == .textOnly
    expect(try ChatMemoryEstimate.defaultMLX(incompatible)).to(throwError())
  }

  func testAdmissionReservesTileBuffersAndIndependentParallelDecoderCaches() throws {
    let directory = try fixture(metadata)
    let base = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(descriptor(directory)))
    let cropped = metadata.replacingOccurrences(of: "[128,128]", with: "[1024,1024]")
      .replacingOccurrences(of: #""image_size":128"#, with: #""image_size":1024"#)
    let largeProcessor = processor.replacingOccurrences(of: "[128,128]", with: "[1024,1024]")
    try write(cropped, file: "config.json", directory: directory)
    try write(largeProcessor, file: "processor_config.json", directory: directory)
    let model = descriptor(directory)
    let one = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    let tilePixels: Int64 = 6 * 768 * 768 * 3 * 4
    expect(one.prefillBytes - base.prefillBytes) > tilePixels
    let parallel = try ChatMemoryEstimate.estimateMLX(
      model: model,
      config: .init(chat: .init(parallel: 2)),
      metadata: Data(cropped.utf8),
      draftMetadata: nil)
    expect(parallel.parallel) == 2
    expect(parallel.modelBytes) == one.modelBytes
    expect(parallel.cacheBytes) == 2 * one.cacheBytes
    expect(parallel.prefillBytes) == 2 * one.prefillBytes
    expect(parallel.decodeBytes) == 2 * one.decodeBytes
  }

  private func fixture(_ config: String) throws -> URL {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    try write(config, file: "config.json", directory: directory)
    try write(processor, file: "processor_config.json", directory: directory)
    let tokenizer = #"{"added_tokens":[{"id":500,"content":"<image>"}]}"#
    try write(tokenizer, file: "tokenizer.json", directory: directory)
    // Admission reads the safetensors header. The model factory tests load real fixture weights.
    let header = Data(#"{"fixture":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.utf8)
    var prefix = UInt64(header.count).littleEndian
    var shard = withUnsafeBytes(of: &prefix) { Data($0) }
    shard.append(header)
    shard.append(Data([0, 0]))
    try shard.write(to: directory.appendingPathComponent("model.safetensors"))
    return directory
  }

  private func descriptor(_ directory: URL) -> ModelDescriptor {
    // An embedding-like display name cannot override the exact vision architecture.
    let kind = ModelCatalog.inferModelKind(
      modelDir: directory.path, displayName: "ocr2-embedding", slug: nil, fileManager: .default)
    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: directory.path, kind: kind, fileManager: .default)
    return ModelDescriptor(
      id: directory.path,
      displayName: "fixture",
      path: directory.path,
      sizeBytes: 2,
      kind: kind,
      capabilities: capabilities)
  }

  private func write(_ json: String, file: String, directory: URL) throws {
    try Data(json.utf8).write(to: directory.appendingPathComponent(file))
  }
}
