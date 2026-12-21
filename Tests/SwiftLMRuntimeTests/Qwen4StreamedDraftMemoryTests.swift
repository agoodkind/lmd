//
//  Qwen4StreamedDraftMemoryTests.swift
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

final class Qwen4StreamedDraftMemoryTests: XCTestCase {
  func testQwen4StreamedDFlash2ReservesDraftAndExpertStorage() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let fixture = try qwen4StreamedDraftFixture(in: root)
    let model = fixture.model
    let metadata = fixture.metadata
    let config = fixture.config
    let result = try ChatMemoryEstimate.estimateQwen4ExpertDFlash2(
      model: model, metadata: metadata, config: config)
    let experts = try XCTUnwrap(result.expertStreaming)
    let draftPath = try XCTUnwrap(config.chat?.draftModel)
    let draftMetadata = try Data(contentsOf: URL(fileURLWithPath: draftPath + "/config.json"))
    let reference = try ChatMemoryEstimate.estimateOrdinary(
      metadata: metadata,
      modelBytes: model.sizeBytes - experts.streamedBytes,
      contextLength: config.contextLength,
      gguf: nil,
      options: config.chat,
      draftBytes: try XCTUnwrap(config.draftBytes),
      draftMetadata: draftMetadata,
      allocatorPaddingBytes: 0,
      float32Weights: true)
    let expertsPerLayer: Int64 = 4
    let projectionCount: Int64 = 3
    let layerCount: Int64 = 2
    let hiddenWidth: Int64 = 8
    let bytesPerFloat = Int64(MemoryLayout<Float>.size)
    let draftWindow: Int64 = 4
    let draftHeadWidth: Int64 = 4
    expect(experts.streamedBytes)
      == layerCount * projectionCount * expertsPerLayer * hiddenWidth * hiddenWidth * bytesPerFloat
    expect(result.draftCacheBytes) == draftWindow * 2 * draftHeadWidth * bytesPerFloat
    expect(result.draftBytes) == config.draftBytes
    expect(result.cacheBytes) == reference.cacheBytes
    expect(result.totalBytes) == reference.totalBytes + experts.cacheLimitBytes
      + experts.workspaceBytes
    let missingDraft = ModelLoadConfig(contextLength: config.contextLength, chat: config.chat)
    expect {
      try ChatMemoryEstimate.estimateQwen4ExpertDFlash2(
        model: model, metadata: metadata, config: missingDraft)
    }.to(throwError())
  }

  func testStreamedSelectorReservesCandidateScoresAndPaths() throws {
    let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let fixture = try qwen4StreamedDraftFixture(in: root)
    func estimate() throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimateQwen4ExpertDFlash2(
        model: fixture.model, metadata: fixture.metadata, config: fixture.config)
    }
    let linear = try estimate()
    let path = root.appending(component: "draft/config.json")
    let metadata = try String(contentsOf: path, encoding: .utf8)
    let selector = metadata.replacingOccurrences(
      of: #""mask_token_id":15"#, with: #""mask_token_id":15,"selector_top_k":3,"selector_rank":2"#)
    try Data(selector.utf8).write(to: path)
    let trees = try estimate()
    let scores: Int64 = 4 * 3 * (1 + 2 * 3)
    let nodes = 6 * Int64(MemoryLayout<(Int, Int?)>.stride)
    expect(trees.decodeBytes) == linear.decodeBytes + scores + nodes
    expect(trees.expertStreaming) == linear.expertStreaming
  }

  private struct Fixture {
    let model: ModelDescriptor
    let metadata: Data
    let config: ModelLoadConfig
  }

  private func qwen4StreamedDraftFixture(in root: URL) throws -> Fixture {
    let metadata = Data(
      """
      {"model_type":"qwen4_moe_text","hidden_size":8,"num_hidden_layers":2,"vocab_size":16,
       "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"dtype":"float32",
       "eos_token_id":0,"rms_norm_eps":1e-6,"tie_word_embeddings":false,
       "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.5},
       "layer_types":["linear_attention","full_attention"],"indexer_n_heads":2,
       "indexer_kv_heads":1,"indexer_head_dim":4,"indexer_compress_ratio":2,"indexer_budget":2,
       "linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":4,
       "linear_value_head_dim":4,"linear_conv_kernel_dim":3,"output_gate_type":"sigmoid",
       "hc_count":2,"hc_lowrank":4,
       "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,
       "shared_expert_intermediate_size":8,"ple_layer_ids":[],"ple_embed_dim":8,
       "ple_conv_kernel_size":2,"ngram_size":3,"ngram_vocab_size_base":11,"heads_per_ngram":1}
      """.utf8)
    let draftMetadata = Data(
      """
      {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"float32",
       "hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
       "head_dim":4,"intermediate_size":16,"vocab_size":16,"block_size":4,"sliding_window":4,
       "layer_types":["sliding_attention"],"is_causal":true,
       "dflash_config":{"target_layer_ids":[0],"mask_token_id":15}}
      """.utf8)
    let draft = root.appendingPathComponent("draft")
    try FileManager.default.createDirectory(at: draft, withIntermediateDirectories: false)
    try metadata.write(to: root.appendingPathComponent("config.json"))
    try draftMetadata.write(to: draft.appendingPathComponent("config.json"))
    let targetBytes = try writeQwen4WeightFixture(in: root, tensors: qwen4ExpertTensorShapes())
    let draftBytes = try writeQwen4WeightFixture(in: draft, tensors: ["norm.weight": [8]])
    let model = ModelDescriptor(
      id: "tiny", displayName: "tiny", path: root.path, sizeBytes: targetBytes)
    let options = ChatLoadOptions(
      draftModel: draft.path, speculation: .dflash2, streamExperts: true)
    return Fixture(
      model: model,
      metadata: metadata,
      config: ModelLoadConfig(contextLength: 16, chat: options, draftBytes: draftBytes))
  }

  private func qwen4ExpertTensorShapes() -> [String: [Int]] {
    var result = ["model.embed_tokens.weight": [16, 8]]
    for layer in 0..<2 {
      for projection in ["gate_proj", "up_proj", "down_proj"] {
        result["model.layers.\(layer).mlp.switch_mlp.\(projection).weight"] = [4, 8, 8]
      }
    }
    return result
  }

  private func writeQwen4WeightFixture(in directory: URL, tensors: [String: [Int]]) throws -> Int64
  {
    struct Span: Encodable {
      let shape: [Int]
      let dtype = "F32"
      let dataOffsets: [Int]
    }
    var entries = [String: Span]()
    var count = 0
    for (name, shape) in tensors.sorted(by: { $0.key < $1.key }) {
      let end = count + shape.reduce(1, *) * MemoryLayout<Float>.size
      entries[name] = Span(shape: shape, dataOffsets: [count, end])
      count = end
    }
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    let header = try encoder.encode(entries)
    var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    file.append(header)
    file.append(Data(count: count))
    try file.write(to: directory.appendingPathComponent("model.safetensors"))
    return Int64(file.count)
  }
}
