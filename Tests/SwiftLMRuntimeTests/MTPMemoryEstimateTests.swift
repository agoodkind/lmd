//
//  MTPMemoryEstimateTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class MTPMemoryEstimateTests: XCTestCase {
  private func qwen(_ type: String, layers: Int) -> Data {
    Data(
      """
      {"model_type":"\(type)","text_config":{
        "model_type":"qwen3_5_text","dtype":"float16","vocab_size":64,"hidden_size":16,
        "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
        "intermediate_size":32,"layer_types":["full_attention"],"full_attention_interval":1,
        "linear_num_value_heads":2,"linear_num_key_heads":1,"linear_key_head_dim":8,
        "linear_value_head_dim":8,"linear_conv_kernel_dim":2,"max_position_embeddings":512,
        "mtp_num_hidden_layers":\(layers)}}
      """.utf8)
  }

  private func gemma(_ type: String, width: Int = 16) -> Data {
    Data(
      """
      {"model_type":"\(type)","dtype":"bfloat16","backbone_hidden_size":\(width),"text_config":{
        "hidden_size":16,"intermediate_size":32,"num_hidden_layers":3,"num_attention_heads":2,
        "num_key_value_heads":1,"head_dim":8,"global_head_dim":16,"vocab_size":64,
        "num_kv_shared_layers":1,"sliding_window":8,"max_position_embeddings":32,
        "layer_types":["sliding_attention","full_attention","sliding_attention"]}}
      """.utf8)
  }

  private func estimate(
    _ target: Data, assistant: Data? = nil, context: Int? = nil, languageOnly: Bool = false
  ) throws -> ChatMemoryEstimate {
    let options = ChatLoadOptions(
      languageOnly: languageOnly,
      draftModel: assistant == nil ? nil : "/assistant",
      speculation: .mtp,
      prefillSize: 4,
      parallel: 2)
    return try ChatMemoryEstimate.estimate(
      metadata: target,
      modelBytes: 1_000,
      contextLength: context,
      options: options,
      draftBytes: assistant == nil ? 0 : 500,
      draftMetadata: assistant)
  }

  func testQwenAllocatesIndependentPredictionCachesAtTheGrowthBoundary() throws {
    let target = qwen("qwen3_5", layers: 1)
    let embedded = try estimate(target, context: 256)
    let external = try estimate(target, assistant: qwen("qwen3_5_mtp", layers: 1), context: 257)
    expect(embedded.draftBytes) == 0
    expect(external.draftBytes) == 500
    // Each prediction layer stores 256 rows per allocation, with two 8-element FP16 vectors.
    expect(embedded.draftCacheBytes) == 16_384
    expect(external.draftCacheBytes) == 32_768
    expect(external.totalBytes) == 1_500 + external.cacheBytes + external.draftCacheBytes
      + max(external.prefillBytes, external.decodeBytes)
    expect(try self.estimate(target).contextLength) == 512
  }

  func testTurboQuantConversionKeepsTheNativePredictionCache() throws {
    let target = qwen("qwen3_5", layers: 1)
    func estimate(compressed: Bool) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: target,
        modelBytes: 1_000,
        contextLength: nil,
        options: ChatLoadOptions(speculation: .mtp, turboKV: compressed))
    }
    let native = try estimate(compressed: false)
    let compressed = try estimate(compressed: true)
    expect(compressed.draftCacheBytes) == native.draftCacheBytes
    expect(compressed.totalBytes) == native.totalBytes + native.cacheBytes
  }

  func testParallelPredictionReservesPackedAndExpandedTargetRows() throws {
    let target = qwen("qwen3_5", layers: 1)
    func estimate(_ slots: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: target,
        modelBytes: 1_000,
        contextLength: 256,
        options: ChatLoadOptions(speculation: .mtp, kvFormat: .int8, parallel: slots))
    }
    let serial = try estimate(1)
    let batch = try estimate(2)
    let expanded: Int64 = 256 * 2 * 8 * 4
    expect(batch.draftCacheBytes) == 2 * serial.draftCacheBytes
    expect(batch.prefillBytes) >= 2 * (serial.prefillBytes + 2 * serial.cacheBytes + expanded)
  }

  func testStoredTargetKeepsNativePredictionPrecision() throws {
    let target = qwen("qwen3_5", layers: 1)
    for format in [ChatLoadOptions.KVFormat.bf16, .int8] {
      let estimate = try ChatMemoryEstimate.estimate(
        metadata: target,
        modelBytes: 1_000,
        contextLength: 256,
        options: ChatLoadOptions(speculation: .mtp, kvFormat: format))
      expect(estimate.draftCacheBytes) == 256 * 2 * 8 * 2
      let row: Int64 = format == .bf16 ? 16 : 12
      expect(estimate.cacheBytes) == 256 * 2 * row
    }
  }

  func testPredictionHeadDoesNotReserveReusablePromptCheckpoints() throws {
    let source = try XCTUnwrap(String(data: qwen("qwen3_5", layers: 1), encoding: .utf8))
    let hybrid = source.replacingOccurrences(
      of: #""num_hidden_layers":1"#, with: #""num_hidden_layers":2"#)
    let text = hybrid.replacingOccurrences(
      of: #"["full_attention"]"#, with: #"["linear_attention","full_attention"]"#)
    let longer = text.replacingOccurrences(
      of: #""linear_conv_kernel_dim":2"#, with: #""linear_conv_kernel_dim":4"#)
    let result = try estimate(Data(text.utf8), context: 128)
    let reference = try estimate(Data(longer.utf8), context: 128)
    expect(result.promptSnapshotBytes) == nil
    expect(reference.cacheBytes) > result.cacheBytes
    // Two packed rows and a rollback copy grow with each slot's convolution history.
    let extraHistory = reference.cacheBytes - result.cacheBytes
    expect(reference.prefillBytes - result.prefillBytes) == 3 * extraHistory
  }

  func testVisionMTPReservesPixelsAndTheEncoderForEachSlot() throws {
    let source = qwen("qwen3_5", layers: 1)
    let target = ModelDescriptor(
      id: "vision",
      displayName: "Vision",
      path: "/vision",
      capabilities: ModelCapabilities(vision: true))
    var options = ChatLoadOptions(speculation: .mtp, parallel: 2)
    options.resolveMTPVision(for: target) { _ in true }
    func predict(_ data: Data) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: data, modelBytes: 1_000, contextLength: 64, options: options)
    }
    expect(try predict(source)).to(throwError())
    let text = try XCTUnwrap(String(data: source, encoding: .utf8))
    let vision = Data(
      """
      {"vision_config":{"patch_size":2,"spatial_merge_size":2,"temporal_patch_size":2,
      "in_channels":3,"hidden_size":64,"num_heads":1,"intermediate_size":128,
      "out_hidden_size":16},\(text.dropFirst())
      """.utf8)
    // Each slot retains 256 pixel patches and one residual plus four attention projections.
    let input: Int64 = 256 * 2 * 2 * 3 * 2 * 4
    let encoder: Int64 = 256 * 64 * 2 * 5
    expect(try predict(vision).prefillBytes) == 2 * (input + encoder)
    options = ChatLoadOptions(languageOnly: true, speculation: .mtp, parallel: 2)
    expect(try predict(vision)) == (try predict(source))
  }

  private func imageWorkspace(encoderBytes: Int64 = 2, embeddingBytes: Int64 = 2) throws
    -> ChatMemoryEstimate.ImageWorkspace?
  {
    let vision = Data(
      """
      {"patch_size":2,"spatial_merge_size":2,"temporal_patch_size":2,"in_channels":3,
       "hidden_size":64,"num_heads":1,"intermediate_size":128,"out_hidden_size":16}
      """.utf8)
    return try ChatMemoryEstimate.imageWorkspace(
      vision: vision,
      processor: Data(#"{"max_pixels":64}"#.utf8),
      contextLength: 64,
      multipleImages: true,
      encoderBytes: encoderBytes,
      embeddingBytes: embeddingBytes)
  }

  func testGGUFImageEncoderAndTextEmbeddingPrecision() throws {
    let input: Int64 = 256 * 2 * 2 * 3 * 2 * 4
    let projections: Int64 = 256 * 64 * 5
    let encoder = try XCTUnwrap(imageWorkspace(encoderBytes: 4))
    expect(try encoder.prefillBytes(text: 0)) == input + projections * 4
    let text: Int64 = 400_000
    let merged: Int64 = 64 * 16
    expect(try encoder.prefillBytes(text: text)) == input + merged * 2 + text
    let embeddings = try XCTUnwrap(imageWorkspace(embeddingBytes: 4))
    expect(try embeddings.prefillBytes(text: text)) == input + merged * 4 + text
  }

  func testGGUFMTPReservesTheProjectorOnceAndTheCombinedImageGridPerSlot() throws {
    let model = ModelDescriptor(
      id: "vision",
      displayName: "Vision",
      path: "/vision.gguf",
      capabilities: ModelCapabilities(vision: true))
    var options = ChatLoadOptions(speculation: .mtp, parallel: 2)
    options.resolveMTPVision(for: model) { _ in false }
    let image = try imageWorkspace()
    let workspace = ChatMemoryEstimate.GGUFWorkspace(
      float32Attention: false,
      float32Output: false,
      outputCasts: 0,
      layerCasts: 0,
      image: image
    ) { _ in 0 }
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: qwen("qwen3_5", layers: 1),
      modelBytes: 1_500,
      contextLength: 64,
      gguf: workspace,
      options: options,
      allocatorPaddingBytes: 64)
    // Each slot can fit 64 merged tokens across images, even with a four-token per-image cap.
    let pixels: Int64 = 256 * 2 * 2 * 3 * 2 * 4
    let encoder: Int64 = 256 * 64 * 2 * 5
    expect(estimate.prefillBytes) == 2 * (pixels + encoder)
    expect(estimate.totalBytes) == 1_564 + estimate.cacheBytes + estimate.draftCacheBytes
      + estimate.prefillBytes
  }

  func testGemmaAssistantSharesOnlyTheTargetsOwningLayers() throws {
    for family in ["gemma4", "gemma4_unified"] {
      let target = gemma(family)
      let estimate = try estimate(target, assistant: gemma(family + "_assistant"))
      // Each slot stores eight sliding positions and 32 full positions.
      expect(estimate.cacheBytes) == 4_608
      expect(estimate.draftBytes) == 500
      expect(estimate.draftCacheBytes) == 0
      expect(estimate.contextLength) == 32
      expect(estimate.isLowerBound) == true
      let config = ModelLoadConfig(
        chat: ChatLoadOptions(draftModel: "/assistant", speculation: .mtp), memoryEstimate: estimate
      )
      expect(config.chatContextLength) == 32
    }
  }

  func testRejectsMissingHeadsAndIncompatibleAssistants() {
    let target = gemma("gemma4")
    let assistant = gemma("gemma4_assistant")
    let missing = qwen("qwen3_5", layers: 0)
    expect(try self.estimate(missing)).to(throwError())
    expect(try self.estimate(target)).to(throwError())
    expect(try self.estimate(missing, assistant: assistant)).to(throwError())
    expect(try self.estimate(target, assistant: assistant, languageOnly: true)).to(throwError())
    expect(try self.estimate(target, assistant: self.gemma("gemma4_assistant", width: 8)))
      .to(throwError())
    expect(try self.estimate(target, assistant: assistant, context: .max)).to(throwError())
  }
}
