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

    enum CodingKeys: String, CodingKey {
      case groupSize, bits, mode
      case gate = "model.layers.1.mlp.switch_mlp.gate_proj"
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
    let model = ModelDescriptor(id: "tiny", displayName: "tiny", path: root.path, sizeBytes: 42_000)
    let config = root.appendingPathComponent("config.json")
    try configuration(Fixture(modelType: "qwen2")).write(to: config)
    expect(try ChatMemoryEstimate.miMoDefault(model)) == nil
    try configuration().write(to: config)
    let field = Data(#"{"model.norm.weight":{"data_offsets":[0,40000]}}"#.utf8)
    var length = UInt64(field.count).littleEndian
    var shard = withUnsafeBytes(of: &length) { Data($0) }
    shard.append(field)
    shard.append(Data(repeating: 0, count: 40_000))
    try shard.write(to: root.appendingPathComponent("model.safetensors"))
    let estimate = try XCTUnwrap(ChatMemoryEstimate.miMoDefault(model))
    expect(estimate.totalBytes) == 65_536
    expect(estimate.allocatorPaddingBytes) == 23_536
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
    expect(estimate.allocatorPaddingBytes) == 65_536 - estimate.modelBytes
    expect(estimate.cacheBytes) == 3_456
    expect(estimate.promptSnapshotBytes) == 3_264
    expect(estimate.prefillBytes) == 9_222
    let load = ModelLoadConfig(chat: options, memoryEstimate: estimate)
    expect(load.reservationBytes(for: model)) == 174_648
    expect(load.chatContextLength) == 12
  }

  private func writeExpertShard(in root: URL) throws -> Int {
    let prefix = "model.layers.1.mlp.switch_mlp"
    let header = Data(
      """
      {
        "model.embed_tokens.weight":{"dtype":"BF16","shape":[320,64],"data_offsets":[0,40960]},
        "\(prefix).gate_proj.weight":{"dtype":"U32","shape":[4,32,16],"data_offsets":[40960,49152]},
        "\(prefix).gate_proj.scales":{"dtype":"BF16","shape":[4,32,1],"data_offsets":[49152,49408]},
        "\(prefix).gate_proj.biases":{"dtype":"BF16","shape":[4,32,1],"data_offsets":[49408,49664]},
        "\(prefix).up_proj.weight":{"dtype":"U32","shape":[4,32,8],"data_offsets":[49664,53760]},
        "\(prefix).up_proj.scales":{"dtype":"U8","shape":[4,32,2],"data_offsets":[53760,54016]},
        "\(prefix).down_proj.weight":{"dtype":"U32","shape":[4,64,4],"data_offsets":[54016,58112]},
        "\(prefix).down_proj.scales":{"dtype":"U8","shape":[4,64,1],"data_offsets":[58112,58368]}
      }
      """.utf8)
    var data = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    data.append(header)
    data.append(Data(count: 58_368))
    try data.write(to: root.appendingPathComponent("model.safetensors"))
    return data.count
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
