//
//  MiMoMemoryEstimateTests.swift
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

final class MiMoMemoryEstimateTests: XCTestCase {
  private struct Packing: Codable {
    struct Affine: Codable {
      var groupSize = 64
      var bits = 8
      var mode = "affine"
    }

    var groupSize = 32
    var bits = 4
    var mode = "mxfp4"
    var gate = Affine()
    var denseGate: Affine? = .init()

    enum CodingKeys: String, CodingKey {
      case groupSize, bits, mode
      case gate = "model.layers.1.mlp.switch_mlp.gate_proj"
      case denseGate = "model.layers.0.mlp.gate_proj"
    }
  }

  private struct Fixture: Codable {
    var quantization: Packing?
    var modelType = "mimo_v2"
    var architectures = ["MiMoV2ForCausalLM"]
    var dtype = "bfloat16"
    var hiddenAct = "silu"
    var vocabSize = 64
    var hiddenSize = 64
    var intermediateSize = 64
    var numHiddenLayers = 2
    var numAttentionHeads = 2
    var numKeyValueHeads = 1
    var headDim = 64
    var vHeadDim = 32
    var hybridLayerPattern = [0, 1]
    var swaNumAttentionHeads = 4
    var swaNumKeyValueHeads = 2
    var swaHeadDim = 32
    var swaVHeadDim = 16
    var slidingWindowSize = 4
    var partialRotaryFactor = 0.5
    var ropeTheta = 10_000_000
    var swaRopeTheta = 10_000
    var attentionValueScale = 0.707
    var addFullAttentionSinkBias = false
    var addSwaAttentionSinkBias = true
    var moeLayerFreq = [0, 1]
    var numExpertsPerTok = 2
    var moeIntermediateSize = 32
    var nRoutedExperts = 4
    var nGroup = 1
    var topkGroup = 1
    var topkMethod = "noaux_tc"
    var scoringFunc = "sigmoid"
    var normTopkProb = true
    var layernormEpsilon = 0.000001
    var maxPositionEmbeddings = 2_048
  }

  private func configuration(_ fixture: Fixture = Fixture()) throws -> Data {
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    return try encoder.encode(fixture)
  }

  func testMixedWindowsUseSeparateKeyAndValueWidthsAndOneSinkPerQueryHead() throws {
    func estimate(sinks: Bool) throws -> ChatMemoryEstimate {
      // Keep expert workspace below attention workspace in both decode cases.
      let fixture = Fixture(addSwaAttentionSinkBias: sinks, moeIntermediateSize: 16)
      return try ChatMemoryEstimate.estimate(
        metadata: configuration(fixture),
        modelBytes: 1_000,
        contextLength: 12,
        options: .init(prefillSize: 3))
    }
    let result = try estimate(sinks: true)
    // Each layer uses 192 bytes per row. The four-row window retains two extra prefill rows.
    expect(result.cacheBytes) == 3_456
    expect(result.promptSnapshotBytes) == 3_264
    expect(result.kvBits) == 16
    expect(result.prefillBytes) == 9_222
    expect(result.decodeBytes) == 5_280
    expect(result.totalBytes) == 16_942
    let ordinary = try estimate(sinks: false)
    expect(result.prefillBytes - ordinary.prefillBytes) == 144
    expect(result.decodeBytes - ordinary.decodeBytes) == 48
    expect(ordinary.cacheBytes) == result.cacheBytes
  }

  func testRoutedActivationsScaleWithSelectedExpertsAndParallelSlots() throws {
    let result = try ChatMemoryEstimate.estimate(
      metadata: configuration(Fixture(moeIntermediateSize: 64)),
      modelBytes: 1_000,
      contextLength: 12,
      options: .init(promptCacheEntries: 3, prefillSize: 3, parallel: 2))
    // Two experts use 2,080 bytes per token for routing, projections and reduction.
    expect(result.prefillBytes) == 2 * (3_456 + 3 * (128 + 2_080))
    expect(result.decodeBytes) == 2 * (3_456 + 128 + 2_080)
    expect(result.cacheBytes) == 6_912
    expect(result.promptSnapshotBytes) == 9_792
  }

  func testUnboundedCacheGrowsByPagesAndReservesDeferredConversion() throws {
    let metadata = try configuration()
    let empty = try ChatMemoryEstimate.estimate(
      metadata: metadata, modelBytes: 1_000, contextLength: nil)
    expect(empty.isLowerBound) == true
    expect(empty.totalBytes) == 1_000
    let native = try ChatMemoryEstimate.estimate(
      metadata: metadata,
      modelBytes: 1_000,
      contextLength: nil,
      options: .init(prefillSize: 3),
      activeTokens: 12)
    // Metal pads the 256-row key and value buffers independently.
    expect(native.cacheBytes) == 32_768 + 16_384 + 1_152
    let affine = try ChatMemoryEstimate.estimate(
      metadata: metadata,
      modelBytes: 1_000,
      contextLength: nil,
      options: .init(prefillSize: 3),
      kvBits: 4,
      activeTokens: 12)
    expect(affine.kvBits) == 4
    expect(affine.cacheBytes) == 267 * (48 + 12) + 1_152
    expect(affine.prefillBytes) == native.prefillBytes
    expect(affine.promptSnapshotBytes) == nil
  }

  func testMiMoRejectsUnsupportedCacheModesAndInvalidGeometry() throws {
    for options in [
      ChatLoadOptions(kvFormat: .int8), .init(kvFormat: .bf16), .init(turboKV: true),
      .init(kvBits: .four), .init(stateFormat: .bf16), .init(activeKVDiskMB: 1),
    ] {
      let data = try configuration()
      expect(
        try ChatMemoryEstimate.estimate(
          metadata: data, modelBytes: 1_000, contextLength: 12, options: options)
      ).to(throwError())
    }
    let changes = [
      Fixture(hybridLayerPattern: [1]), Fixture(swaNumKeyValueHeads: 3),
      Fixture(vHeadDim: 0), Fixture(numExpertsPerTok: 5), Fixture(attentionValueScale: 0),
      Fixture(slidingWindowSize: 0), Fixture(swaVHeadDim: Int.max),
    ]
    for change in changes {
      let data = try configuration(change)
      expect(try ChatMemoryEstimate.estimate(metadata: data, modelBytes: 1_000, contextLength: 12))
        .to(throwError())
    }
  }

  func testAutomaticAdmissionAccountsForWeightPaddingOnlyOnMiMo() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let bytes = try writeExpertShard(in: root)
    let model = ModelDescriptor(
      id: "tiny", displayName: "tiny", path: root.path, sizeBytes: Int64(bytes))
    let config = root.appendingPathComponent("config.json")
    try configuration(Fixture(modelType: "qwen2")).write(to: config)
    expect(try ChatMemoryEstimate.miMoDefault(model)) == nil
    try configuration(Fixture(quantization: .init(), vocabSize: 320)).write(to: config)
    let estimate = try XCTUnwrap(ChatMemoryEstimate.miMoDefault(model))
    // Each 40,960-byte vocabulary projection occupies a 65,536-byte Metal allocation.
    expect(estimate.totalBytes) == 244_112
    expect(estimate.allocatorPaddingBytes) == 244_112 - model.sizeBytes
    expect(estimate.isLowerBound) == true
  }

  func testStreamedMiMoInspectsOnlyTheRoutedLayerAndPadsResidentWeights() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let metadata = try configuration(Fixture(quantization: .init(), vocabSize: 320))
    try metadata.write(to: root.appendingPathComponent("config.json"))
    let shard = try writeExpertShard(in: root)
    let bytes = Int64(shard + metadata.count)
    let model = ModelDescriptor(id: "test", displayName: "test", path: root.path, sizeBytes: bytes)
    let options = ChatLoadOptions(streamExperts: true, prefillSize: 3)
    let estimate = try ChatMemoryEstimate.estimateStreaming(
      model: model, metadata: metadata, contextLength: 12, options: options)
    let storage = try XCTUnwrap(estimate.expertStreaming)
    // Four experts store one affine gate and two MXFP4 projections each.
    expect(storage.streamedBytes) == 17_408
    // The two active experts each allocate seven subpage buffers.
    expect(storage.cacheLimitBytes) == 17_394
    // Reserve the largest gate read and 32 tokens of routed activations.
    expect(storage.workspaceBytes) == 2_048 + 32 * 2 * (64 + 32) * 3 * 4
    expect(estimate.modelBytes) == bytes - storage.streamedBytes
    expect(estimate.allocatorPaddingBytes) == 226_704 - estimate.modelBytes
    expect(estimate.cacheBytes) == 3_456
    expect(estimate.promptSnapshotBytes) == 3_264
    expect(estimate.prefillBytes) == 9_222
    let load = ModelLoadConfig(chat: options, memoryEstimate: estimate)
    expect(load.reservationBytes(for: model)) == 335_816
    expect(load.chatContextLength) == 12
  }

}

// MARK: - MiMoMemoryEstimateTests

extension MiMoMemoryEstimateTests {
  private enum ElementType: String, Encodable {
    case bf16 = "BF16"
    case f16 = "F16"
    case f32 = "F32"
    case u8 = "U8"
    case u32 = "U32"

    var bytes: Int {
      switch self {
      case .u8: 1
      case .bf16, .f16: 2
      case .u32, .f32: 4
      }
    }
  }

  private func writeExpertShard(
    in root: URL, valueType: ElementType = .bf16, omit: String? = nil
  ) throws -> Int {
    struct Tensor: Encodable {
      let dtype: ElementType
      let shape: [Int]
      let dataOffsets: [Int]
    }
    var tensors = [String: Tensor]()
    var bytes = 0
    func add(_ path: String, _ shape: [Int], _ dtype: ElementType = .bf16) {
      if path == omit { return }
      let end = bytes + shape.reduce(1, *) * dtype.bytes
      tensors[path] = Tensor(dtype: dtype, shape: shape, dataOffsets: [bytes, end])
      bytes = end
    }
    add("model.embed_tokens.weight", [320, 64])
    add("lm_head.weight", [320, 64])
    add("model.norm.weight", [64])
    for index in 0...1 {
      let path = "model.layers.\(index)."
      add(path + "input_layernorm.weight", [64])
      add(path + "post_attention_layernorm.weight", [64])
      add(path + "self_attn.q_proj.weight", [128, 64])
      add(path + "self_attn.k_proj.weight", [64, 64])
      add(path + "self_attn.v_proj.weight", [32, 64], valueType)
      add(path + "self_attn.o_proj.weight", [64, 64])
    }
    add("model.layers.1.self_attn.attention_sink_bias", [4])
    let dense = "model.layers.0.mlp."
    add(dense + "gate_proj.weight", [64, 16], .u32)
    add(dense + "gate_proj.scales", [64, 1])
    add(dense + "gate_proj.biases", [64, 1])
    add(dense + "up_proj.weight", [64, 64])
    add(dense + "down_proj.weight", [64, 64])
    add("model.layers.1.mlp.gate.weight", [4, 64])
    add("model.layers.1.mlp.gate.e_score_correction_bias", [4])
    let prefix = "model.layers.1.mlp.switch_mlp."
    add(prefix + "gate_proj.weight", [4, 32, 16], .u32)
    add(prefix + "gate_proj.scales", [4, 32, 1])
    add(prefix + "gate_proj.biases", [4, 32, 1])
    add(prefix + "up_proj.weight", [4, 32, 8], .u32)
    add(prefix + "up_proj.scales", [4, 32, 2], .u8)
    add(prefix + "down_proj.weight", [4, 64, 4], .u32)
    add(prefix + "down_proj.scales", [4, 64, 1], .u8)
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    var header = try encoder.encode(tensors)
    while !header.count.isMultiple(of: 8) { header.append(32) }
    var data = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    data.append(header)
    data.append(Data(count: bytes))
    try data.write(to: root.appendingPathComponent("model.safetensors"))
    return data.count
  }

  func testAdmissionRejectsMissingResidentWeightsAndQuantizationOverrides() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    for missing in [
      "model.layers.0.mlp.down_proj.weight", "model.layers.1.self_attn.q_proj.weight",
      "model.layers.0.mlp.gate_proj.biases", "model.layers.1.mlp.gate.e_score_correction_bias",
      "model.layers.1.self_attn.attention_sink_bias", "model.norm.weight", nil,
    ] {
      var packing = Packing()
      if missing == nil { packing.denseGate = nil }
      let metadata = try configuration(Fixture(quantization: packing, vocabSize: 320))
      try metadata.write(to: root.appendingPathComponent("config.json"))
      let bytes = try writeExpertShard(in: root, omit: missing)
      let model = ModelDescriptor(
        id: "tiny", displayName: "tiny", path: root.path, sizeBytes: Int64(bytes))
      expect(try ChatMemoryEstimate.miMoDefault(model)).to(throwError())
      expect {
        try ChatMemoryEstimate.estimateStreaming(
          model: model, metadata: metadata, contextLength: 12, options: .init(streamExperts: true))
      }.to(throwError())
    }
  }

  func testWiderStoragePromotesAttentionAndSnapshotsInBothLoadModes() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let cases: [(String, ElementType)] = [
      ("bfloat16", .f32), ("bfloat16", .f16), ("float32", .bf16),
    ]
    for (declared, tensor) in cases {
      let metadata = try configuration(
        Fixture(quantization: .init(), dtype: declared, vocabSize: 320))
      try metadata.write(to: root.appendingPathComponent("config.json"))
      let bytes = try writeExpertShard(in: root, valueType: tensor)
      let model = ModelDescriptor(
        id: "tiny", displayName: "tiny", path: root.path, sizeBytes: Int64(bytes))
      let resident = try ChatMemoryEstimate.estimateMLX(
        model: model,
        config: .init(contextLength: 12, chat: .init(prefillSize: 3)),
        metadata: metadata,
        draftMetadata: nil)
      let streamed = try ChatMemoryEstimate.estimateStreaming(
        model: model,
        metadata: metadata,
        contextLength: 12,
        options: .init(streamExperts: true, prefillSize: 3))
      for estimate in [resident, streamed] {
        expect(estimate.kvBits) == 32
        expect(estimate.cacheBytes) == 6_912
        expect(estimate.promptSnapshotBytes) == 6_528
        expect(estimate.prefillBytes) > 9_222
      }
    }
  }

  func testStreamedMiMoReservesLongExpertOutputsAndDefaultContext() throws {
    let metadata = try configuration()
    let options = ChatLoadOptions(streamExperts: true, promptCacheEntries: 2, prefillSize: 65)
    let plan = Data(#"{"streamed_bytes":900,"cache_limit_bytes":100,"workspace_bytes":200}"#.utf8)
    let streamed = try ChatMemoryEstimate.estimateStreaming(
      metadata: metadata, modelBytes: 1_000, contextLength: nil, options: options
    ) {
      try JSONDecoder().decode(ChatMemoryEstimate.ExpertStorage.self, from: plan)
    }
    let resident = try ChatMemoryEstimate.estimate(
      metadata: metadata,
      modelBytes: 1_000,
      contextLength: 2_048,
      options: .init(promptCacheEntries: 2, prefillSize: 65))
    expect(streamed.contextLength) == 2_048
    expect(streamed.cacheBytes) == resident.cacheBytes
    expect(streamed.promptSnapshotBytes) == resident.promptSnapshotBytes
    expect(streamed.prefillBytes - resident.prefillBytes) == 65 * 64 * 4 * 2
    expect(streamed.totalBytes) == resident.totalBytes - 900 + 100 + 200 + 65 * 64 * 4 * 2
  }

  func testStreamingRejectsDenseMiMoAndIncompatibleOptionsBeforeReadingWeights() throws {
    func estimate(_ fixture: Fixture, _ options: ChatLoadOptions) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimateStreaming(
        metadata: configuration(fixture), modelBytes: 1_000, contextLength: 16, options: options
      ) {
        fail("Invalid MiMo options should fail before shard inspection.")
        throw ChatMemoryEstimate.EstimationError.invalid("Unexpected inspection.")
      }
    }
    let dense = Fixture(moeLayerFreq: [0, 0])
    expect(try estimate(dense, .init(streamExperts: true))).to(throwError())
    for options in [
      ChatLoadOptions(streamExperts: true, parallel: 2),
      .init(streamExperts: true, preemption: true),
      .init(streamExperts: true, kvFormat: .int8),
      .init(streamExperts: true, kvBits: .four),
      .init(streamExperts: true, turboKV: true),
      .init(speculation: .mtp, streamExperts: true),
    ] {
      expect(try estimate(Fixture(), options)).to(throwError())
    }
  }
}
