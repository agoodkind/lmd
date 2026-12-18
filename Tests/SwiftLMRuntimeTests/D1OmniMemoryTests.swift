//
//  D1OmniMemoryTests.swift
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

final class D1OmniMemoryTests: XCTestCase {
  private let fixture = """
    {"model_type":"d1_omni","architectures":["D1OmniModel"],"max_length":640,
     "bos_token_id":1,"head_layers":2,"projector_hidden_size":64,
     "text_config":{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
       "num_attention_heads":1,"num_key_value_heads":1,
       "layer_types":["conv","full_attention"],"max_position_embeddings":128000},
     "vision_config":{"model_type":"siglip2_vision_model","hidden_size":64,"intermediate_size":128,
       "num_hidden_layers":1,"num_attention_heads":1,"patch_size":16},
     "audio_config":{"n_layers":1,"d_model":64,"feat_in":16,"n_heads":1,
       "subsampling_conv_channels":4,"residual_width":16}}
    """

  private func estimate(
    _ metadata: String, languageOnly: Bool = false, context: Int = 4_096
  ) throws -> ChatMemoryEstimate {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    try Data(metadata.utf8).write(to: url.appendingPathComponent("config.json"))
    let result = try ChatMemoryEstimate.estimateD1(
      directory: url,
      modelBytes: 1_000_000,
      contextLength: context,
      options: .init(languageOnly: languageOnly, prefillSize: 128))
    return try XCTUnwrap(result)
  }

  func testOmniUsesRootContextAndReservesTheSharedMediaPrefix() throws {
    let text = try estimate(fixture, languageOnly: true)
    let media = try estimate(fixture)
    expect(text.contextLength) == 640
    expect(media.contextLength) == 640
    expect(text.cacheBytes) == 0
    // The prefix leaves at least 64 prompt tokens. One layer retains K and V, one retains a tap.
    let prefixBytes: Int64 = (640 - 64) * 2 * 64 * 4 + 64 * 4
    expect(media.cacheBytes) == prefixBytes
    let pixels: Int64 = 11 * 1_024 * 16 * 16 * 3 * 4
    expect(media.prefillBytes - text.prefillBytes) > pixels
    expect(media.totalBytes) == media.modelBytes + media.cacheBytes + media.prefillBytes
    expect(media.parallel) == 1
    expect(media.decodeBytes) == 0
  }

  func testOmniAccountsForEachAudioAttentionLayer() throws {
    let extraAudio = fixture.replacingOccurrences(of: #""n_layers":1"#, with: #""n_layers":256"#)
    let base = try estimate(fixture)
    let large = try estimate(extraAudio)
    expect(large.prefillBytes) > base.prefillBytes
    expect(large.cacheBytes) == base.cacheBytes
    let text = try estimate(fixture, languageOnly: true)
    let largeText = try estimate(extraAudio, languageOnly: true)
    expect(largeText.prefillBytes) == text.prefillBytes
  }

  func testOmniReservesOneImageTowerWhileRetainingAllPrefixes() throws {
    let decoder = JSONDecoder()
    let model = try decoder.decode(ChatMemoryEstimate.D1OmniMetadata.self, from: Data(fixture.utf8))
    let deeper = fixture.replacingOccurrences(
      of: #""num_hidden_layers":1"#, with: #""num_hidden_layers":2"#)
    let deeperModel = try decoder.decode(
      ChatMemoryEstimate.D1OmniMetadata.self, from: Data(deeper.utf8))
    let width: Int64 = 64
    let budget = ChatMemoryEstimate.D1Budget(tokens: 640, step: 128, images: true)
    let shallow = try ChatMemoryEstimate.D1OmniMediaBudget(model, width: width)
    let deep = try ChatMemoryEstimate.D1OmniMediaBudget(deeperModel, width: width)
    let views = ChatMemoryEstimate.D1OmniMediaBudget.views
    let patches = ChatMemoryEstimate.D1OmniMediaBudget.patches
    let layer = try budget.layerWork(
      hidden: width, intermediate: 128, queries: width, rows: views * patches)
    let attention = try budget.attentionWork(
      heads: 1, dimension: width, queries: patches, keys: patches)
    expect(try deep.imageWorkspace(budget) - shallow.imageWorkspace(budget))
      == layer + views * attention
    expect(shallow.imagePrefixPositions) == 4 * 11 * 256
  }

  func testOmniRejectsInvalidWorkspaceDimensions() throws {
    expect(try self.estimate(self.fixture, context: 63)).to(throwError())
    let invalid = fixture.replacingOccurrences(of: #""patch_size":16"#, with: #""patch_size":8"#)
    expect(try self.estimate(invalid)).to(throwError())
    let broken = fixture.replacingOccurrences(of: #""n_heads":1"#, with: #""n_heads":0"#)
    expect(try self.estimate(broken)).to(throwError())
  }
}
