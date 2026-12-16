//
//  D1MemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class D1MemoryTests: XCTestCase {
  private let lfm2 = """
    {"model_type":"lfm2_vl","architectures":["Lfm2VlForConditionalGeneration"],
     "auto_map":{"AutoModel":"modeling_d1.D1Model"},"dtype":"bfloat16",
     "text_config":{"model_type":"lfm2","vocab_size":320,"hidden_size":16,"num_hidden_layers":2,
       "num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":32,
       "block_auto_adjust_ff_dim":false,"layer_types":["conv","full_attention"],
       "max_position_embeddings":4096},
     "vision_config":{"model_type":"siglip2_vision_model","hidden_size":16,"intermediate_size":32,
       "num_hidden_layers":1,"num_attention_heads":2,"num_patches":16},
     "projector_hidden_size":16,"image_token_id":303}
    """

  private let lfm3 = """
    {"model_type":"lfm3_vl","architectures":["D1Model"],"d1_attention":"set",
     "d1_codes":2,"d1_set_size":16,"d1_vision_max_pixels":1638400,"dtype":"float16",
     "text_config":{"model_type":"lfm3","vocab_size":1024,"hidden_size":32,"num_hidden_layers":3,
       "num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":64,
       "layer_types":["conv","full_attention","sliding_attention"],"max_position_embeddings":4096},
     "vision_config":{"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,
       "num_key_value_heads":1,"in_channels":3,"num_hidden_layers":1,"patch_size":16,
       "temporal_patch_size":2,"spatial_merge_size":2,"layer_types":["full_attention"],
       "conv_kernel_size":3,"norm_eps":0.00001,
       "rope_parameters":{"rope_theta":10000,"rope_type":"axial"}},
     "downsample_factor":2,"projector_hidden_size":64,"image_token_id":303,
     "video_token_id":304,"projector_hidden_act":"gelu","projector_bias":true,
     "projector_layer_norm_eps":0.000001}
    """

  private let processor = """
    {"processor_class":"Lfm3VlProcessor","image_processor":{"patch_size":16,"merge_size":2,
     "temporal_patch_size":2,"size":{"shortest_edge":65536,"longest_edge":16777216},
     "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}}
    """

  private func fixture(_ metadata: String, image: String? = nil) throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    try Data(metadata.utf8).write(to: url.appendingPathComponent("config.json"))
    if let image {
      try Data(image.utf8).write(to: url.appendingPathComponent("processor_config.json"))
    }
    return url
  }

  private func estimate(
    _ url: URL, _ options: ChatLoadOptions = ChatLoadOptions(), length: Int = 512
  ) throws -> ChatMemoryEstimate? {
    try ChatMemoryEstimate.estimateD1(
      directory: url, modelBytes: 1_000_000, contextLength: length, options: options)
  }

  func testPrefixAndPaddedBranchCachesIncludeConvolutionState() throws {
    let model = try fixture(lfm2)
    let options = ChatLoadOptions(languageOnly: true, prefillSize: 4)
    let text = try XCTUnwrap(estimate(model, options))
    let vision = try XCTUnwrap(estimate(model, ChatLoadOptions(prefillSize: 4)))
    // One KV layer adds at most 255 spare positions per branch and prefix.
    let history: Int64 = (512 + 255 + 512 + 4 * 255) * 2 * 8 * 2
    let conv: Int64 = (1 + 4) * 2 * 16 * 2
    expect(text.cacheBytes) == history + conv
    expect(text.kvBits) == 16
    expect(text.parallel) == 1
    expect(vision.cacheBytes) == text.cacheBytes
    expect(vision.modelBytes) == text.modelBytes
    expect(vision.prefillBytes) > text.prefillBytes
    let one = try XCTUnwrap(estimate(model, ChatLoadOptions(languageOnly: true, prefillSize: 1)))
    // A single long continuation still evaluates every row. Only the logits batch changes.
    expect(text.prefillBytes - one.prefillBytes) == 3 * 3 * 320 * 4
    let capped = try XCTUnwrap(estimate(model, options, length: 8_192))
    expect(capped.contextLength) == 4_096
    expect(capped.totalBytes) == capped.modelBytes + capped.cacheBytes + capped.prefillBytes
  }

  func testPackedGroupsReserveTiledAttentionAndOnlySelectedAnswerEmbeddings() throws {
    let model = try fixture(lfm3, image: processor)
    let options = ChatLoadOptions(languageOnly: true, prefillSize: 8)
    let text = try XCTUnwrap(estimate(model, options))
    let vision = try XCTUnwrap(estimate(model, ChatLoadOptions(prefillSize: 8)))
    let inputs: Int64 = 512 * 4 * 16 * 16 * 2 * 3 * 4
    expect(vision.prefillBytes - text.prefillBytes) >= inputs
    expect(vision.cacheBytes) == 0
    expect(vision.decodeBytes) == 0
    let smaller = lfm3.replacingOccurrences(of: #""d1_set_size":16"#, with: #""d1_set_size":4"#)
    let other = try XCTUnwrap(estimate(fixture(smaller, image: processor), options))
    let readout: Int64 = (16 - 4) * 255 * 2 * (32 + 1) * 4
    expect(text.prefillBytes - other.prefillBytes) == readout
    let wider = try XCTUnwrap(estimate(model, ChatLoadOptions(languageOnly: true, prefillSize: 16)))
    let scoresAndMask: Int64 = (16 - 8) * 512 * (2 * 2 * 4 + 4)
    expect(wider.prefillBytes - text.prefillBytes) == scoresAndMask
  }

  func testOnlyCompatibleD1DeclarationsSelectDecisionAdmission() throws {
    let chat = try fixture(lfm2.replacingOccurrences(of: "D1Model", with: "AutoModel"))
    expect(try self.estimate(chat)?.modelBytes) == nil
    let alias = try fixture(lfm2.replacingOccurrences(of: "lfm2_vl", with: "lfm2-vl"))
    expect(try self.estimate(alias)?.modelBytes) == 1_000_000
    for invalid in [
      lfm3.replacingOccurrences(of: "lfm3_vl", with: "lfm3_omni"),
      lfm3.replacingOccurrences(of: #""set""#, with: #""causal""#),
      lfm3.replacingOccurrences(of: #""d1_set_size":16"#, with: #""d1_set_size":1"#),
      lfm2.replacingOccurrences(of: "full_attention", with: "sliding_attention"),
      lfm2.replacingOccurrences(of: "4096", with: String(Int.max)),
    ] {
      let model = try fixture(invalid, image: processor)
      expect(try self.estimate(model, length: Int.max)).to(throwError())
    }
    let mismatch = processor.replacingOccurrences(of: #""merge_size":2"#, with: #""merge_size":3"#)
    let broken = try fixture(lfm3, image: mismatch)
    expect(try self.estimate(broken)).to(throwError())
  }

  func testD1RejectsConflictingHeadsAndGenerationControls() throws {
    let model = try fixture(lfm2)
    for options in [
      ChatLoadOptions(parallel: 2), ChatLoadOptions(preemption: true),
      ChatLoadOptions(prefillBackend: .coreML), ChatLoadOptions(kvBits: .four),
      ChatLoadOptions(promptCacheDiskMB: 1), ChatLoadOptions(promptCacheEntries: 2),
      ChatLoadOptions(speculation: .mtp), ChatLoadOptions(adapter: "adapter"),
    ] {
      expect(try self.estimate(model, options)).to(throwError())
    }
    try Data().write(to: model.appendingPathComponent("decision_config.json"))
    expect(try self.estimate(model)).to(throwError())
  }
}
