//
//  DecisionHeadMemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class DecisionHeadMemoryTests: XCTestCase {
  private let modelBytes: Int64 = 2_000_000

  private func metadata(maximum: Int = 4_096, vocabulary: Int = 576) -> Data {
    Data(
      """
      {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",
       "max_position_embeddings":\(maximum),"dtype":"float32","hidden_size":64,
       "num_attention_heads":4,"num_key_value_heads":2,"num_hidden_layers":4,
       "layer_types":["linear_attention","linear_attention","full_attention","full_attention"],
       "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_conv_kernel_dim":4,
       "linear_key_head_dim":32,"linear_value_head_dim":32,
       "head_dim":32,"intermediate_size":128,"vocab_size":\(vocabulary)}}
      """.utf8)
  }

  private func clef(
    heads: Int = 2,
    routing: Int = 1,
    width: Int = 32,
    bytes: Int64 = 160_000
  ) -> ChatMemoryEstimate.DecisionHead {
    let head = Data(
      """
      {"hidden_size":64,"width":\(width),"routing_layers":\(routing),
       "layers":1,"heads":\(heads),"feedforward":64}
      """.utf8)
    return .clef(configuration: head, weightBytes: bytes)
  }

  private func estimate(
    _ head: ChatMemoryEstimate.DecisionHead,
    length: Int? = nil,
    step: Int = 64,
    model: Data? = nil
  ) throws -> ChatMemoryEstimate {
    let value = try ChatMemoryEstimate.estimateDecisionHead(
      metadata: model ?? metadata(),
      head: head,
      modelBytes: modelBytes,
      contextLength: length,
      options: ChatLoadOptions(prefillSize: step, parallel: 4))
    return try XCTUnwrap(value)
  }

  func testOpenJevUsesTheModelNameAndTheQwen35Type() throws {
    func matches(_ path: String) -> Bool {
      ChatMemoryEstimate.hasOpenJevName(URL(fileURLWithPath: path, isDirectory: true))
    }
    expect(matches("/models/OpenJev/plain")) == false
    expect(matches("/hub/models--OpenJev--plain/snapshots/revision")) == false
    expect(matches("/hub/models--Org--OpenJev-Flash-9B/snapshots/revision")) == true
    expect(matches("/models/fixture/openjev")) == true
    let other = try ChatMemoryEstimate.estimateDecisionHead(
      metadata: Data(#"{"model_type":"qwen3"}"#.utf8),
      head: .openJev,
      modelBytes: modelBytes,
      contextLength: nil,
      options: nil)
    expect(other == nil) == true
  }

  func testDecisionModelsReservePixelsAndMergedRowsBeforeScoring() throws {
    let vision = """
      {"vision_config":{"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,
        "hidden_size":32,"intermediate_size":64,"num_heads":2,"out_hidden_size":64},
      """
    let text = metadata(maximum: 4_096)
    let media = Data(vision.utf8) + text.dropFirst()
    let open = try estimate(.openJev)
    let pictured = try estimate(.openJev, model: media)
    let joint = try estimate(clef())
    let images = try estimate(clef(), model: media)
    let pixelBytes: Int64 = 4 * 3 * 2 * 16 * 16 * 4
    let mergedBytes: Int64 = 64 * 4
    let row = pixelBytes + mergedBytes
    let screenshot = pictured.prefillBytes - open.prefillBytes
    let screenshotRows: Int64 = 1_280 * pixelBytes + 4_096 * mergedBytes
    expect(screenshot) >= screenshotRows
    expect(screenshot) < 4_096 * row
    expect(images.prefillBytes - joint.prefillBytes) >= 4_096 * row
    let options = ChatLoadOptions(languageOnly: true, prefillSize: 64, parallel: 4)
    let textOnly = try ChatMemoryEstimate.estimateDecisionHead(
      metadata: media, head: .openJev, modelBytes: modelBytes, contextLength: nil, options: options)
    expect(textOnly) == open

    func readout(_ configuration: Data, limit: Int = 512) throws -> ChatMemoryEstimate {
      let head = Data(#"{"format_id":"d3-code-readout-v1","attention_mode":"causal"}"#.utf8)
      let result = try ChatMemoryEstimate.estimateDecision(
        metadata: configuration,
        decision: head,
        modelBytes: modelBytes,
        contextLength: limit,
        options: ChatLoadOptions(prefillSize: 32))
      return try XCTUnwrap(result)
    }
    expect(try readout(text)).to(throwError())
    let visual = try readout(media)
    expect(visual.prefillBytes) >= 512 * row
    let config = try XCTUnwrap(String(data: media, encoding: .utf8))
    let wrong = config.replacingOccurrences(of: #""qwen3_5""#, with: #""qwen3_5_text""#)
    expect(try readout(Data(wrong.utf8))).to(throwError())
    let long = config.replacingOccurrences(of: "4096", with: "2097152")
    let capped = try readout(Data(long.utf8), limit: 2_097_152)
    expect(capped.contextLength) == 1_048_576
  }

  func testSharedPrefixAndContinuationUseSeparateCachesWithSerialScoring() throws {
    let length = 256
    let open = try estimate(.openJev, length: length)
    let joint = try estimate(clef(), length: length)
    expect(open.cacheBytes) == joint.cacheBytes * 2
    expect(open.cacheBytes) > 0
    expect(open.parallel) == 1
    expect(joint.parallel) == 1
    expect(open.totalBytes) == modelBytes + open.cacheBytes + open.prefillBytes
    expect(joint.totalBytes) == modelBytes + joint.cacheBytes + joint.prefillBytes
    let largerVocabulary = metadata(vocabulary: 1_024)
    let wide = try estimate(.openJev, length: length, model: largerVocabulary)
    let extraLogits: Int64 = (1_024 - 576) * (64 + 2) * 4
    expect(wide.prefillBytes - open.prefillBytes) == extraLogits
    let indexed = try estimate(clef(), length: length, model: largerVocabulary)
    expect(indexed.prefillBytes) == joint.prefillBytes
  }

  func testClefReservesAllOptionQueriesAndBoundsTheJointPrompt() throws {
    let length = 1_024
    let regular = try estimate(clef(), length: length, step: 1)
    let wider = try estimate(clef(heads: 4), length: length, step: 1)
    let scoreDifference = Int64(length * length * 2 * 2 * 4)
    expect(wider.prefillBytes - regular.prefillBytes) == scoreDifference
    let withoutRouting = try estimate(clef(routing: 0), length: length, step: 1)
    expect(regular.prefillBytes) > withoutRouting.prefillBytes
    let large = metadata(maximum: 32_768)
    let capped = try estimate(clef(), model: large)
    expect(capped.contextLength) == 16_384
    let open = try estimate(.openJev, model: large)
    expect(open.contextLength) == 32_768
    expect(try self.estimate(.openJev, length: 0)).to(throwError())
  }

  func testClefRejectsTruncatedWeightsInvalidDimensionsAndOverflow() throws {
    // The 54 tensors in this joint head contain 38,308 BF16 elements.
    let minimum: Int64 = 38_308 * 2
    let valid = try estimate(clef(bytes: minimum))
    expect(valid.totalBytes) > modelBytes
    for invalid in [
      clef(bytes: minimum - 1), clef(bytes: modelBytes), clef(heads: 3),
      clef(routing: -1), clef(width: Int.max - 1),
    ] {
      expect(try self.estimate(invalid)).to(throwError())
    }
    expect(try self.estimate(.openJev, model: self.metadata(vocabulary: Int.max))).to(throwError())
  }
}
