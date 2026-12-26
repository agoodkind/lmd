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

  private func fixture(_ metadata: String) throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    try Data(metadata.utf8).write(to: url.appendingPathComponent("config.json"))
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

  func testOnlyCompatibleD1DeclarationsSelectDecisionAdmission() throws {
    let chat = try fixture(lfm2.replacingOccurrences(of: "D1Model", with: "AutoModel"))
    expect(try self.estimate(chat)?.modelBytes) == nil
    let alias = try fixture(lfm2.replacingOccurrences(of: "lfm2_vl", with: "lfm2-vl"))
    expect(try self.estimate(alias)?.modelBytes) == 1_000_000
    for invalid in [
      lfm2.replacingOccurrences(of: "lfm2_vl", with: "lfm3_vl"),
      lfm2.replacingOccurrences(of: "lfm2_vl", with: "lfm3_omni"),
      lfm2.replacingOccurrences(of: "full_attention", with: "sliding_attention"),
      lfm2.replacingOccurrences(of: "4096", with: String(Int.max)),
    ] {
      let model = try fixture(invalid)
      expect(try self.estimate(model, length: Int.max)).to(throwError())
    }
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
