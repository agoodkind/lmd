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
  private struct Fixture: Codable {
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
}
