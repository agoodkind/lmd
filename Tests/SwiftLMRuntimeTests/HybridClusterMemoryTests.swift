//
//  HybridClusterMemoryTests.swift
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

final class HybridClusterMemoryTests: XCTestCase {
  private struct Tensor: Encodable {
    let dtype = "F32"
    let shape: [Int]
    let dataOffsets: [Int]
  }

  private struct Fixture {
    let model: ModelDescriptor
    let inventory: LayerPartitionRequest

    func estimate(
      cpu: Bool = true, ring: Bool = false, ssh: [String] = [], context: Int = 128
    ) throws -> ChatMemoryEstimate {
      let plan = try JSONEncoder().encode(inventory)
      return try ChatMemoryEstimate.estimateCluster(
        model: model,
        options: .init(plan: plan, cpu: cpu, ring: ring, ssh: ssh),
        contextLength: context)
    }
  }

  private func checkpoint() throws -> Fixture {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let text = """
      {"model_type":"qwen3_5_text","hidden_size":64,"num_hidden_layers":2,
       "num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,
       "linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":32,
       "linear_value_head_dim":32,"linear_conv_kernel_dim":4,"full_attention_interval":2,
       "vocab_size":130,"max_position_embeddings":2048,"intermediate_size":128,
       "tie_word_embeddings":true,"rope_parameters":{"rope_type":"default","rope_theta":100000}}
      """
    let root = Data(
      """
      {"model_type":"qwen3_5","vision_config":{},"text_config":\(text)}
      """.utf8)
    try root.write(to: directory.appendingPathComponent("config.json"))
    let geometry = try Qwen35PartitionConfiguration(configuration: Data(text.utf8))
    var fields: [String: Tensor] = [:]
    var offset = 0
    func add(_ name: String, _ shape: [Int]) {
      let end = offset + shape.reduce(MemoryLayout<Float>.size, *)
      fields[name] = Tensor(shape: shape, dataOffsets: [offset, end])
      offset = end
    }
    add("language_model.model.embed_tokens.weight", [130, 64])
    add("language_model.model.norm.weight", [64])
    for index in 0..<2 {
      for (name, shape) in try geometry.layerShapes(index) {
        add("language_model.model.layers.\(index).\(name)", shape)
      }
    }
    add("vision_tower.projection.weight", [256, 256])
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    let header = try encoder.encode(fields)
    let prefix = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    try (prefix + header + Data(count: offset))
      .write(to: directory.appendingPathComponent("model.safetensors"))
    var weights = try LlamaWeightInventory(configuration: root)
    try weights.add(header: header, payloadBytes: UInt64(offset))
    let inventory = try weights.request(peers: [
      .init(id: "linear", availableBytes: 1_000_000),
      .init(id: "attention", availableBytes: 1_000_000),
    ])
    let model = ModelDescriptor(
      id: "tiny",
      displayName: "tiny",
      path: directory.path,
      capabilities: ModelCapabilities(vision: true))
    return Fixture(model: model, inventory: inventory)
  }

  func testRecurrentPromptBoundariesSurviveConcurrentDecode() throws {
    let fixture = try checkpoint()
    let local = try fixture.estimate()
    let ring = try fixture.estimate(ring: true)
    // The recurrent state has three convolution rows and two FP32 matrices.
    let state: Int64 = 4 * (3 * 128 + 2 * 32 * 32)
    let attention: Int64 = 2 * 256 * 64 * 4
    expect(local.parallel) == 2
    expect(local.promptSnapshotBytes) == 2 * (2 * state + attention)
    expect(local.cacheBytes) == 2 * (3 * state + attention)
    expect(ring.parallel) == 2
    expect(ring.cacheBytes) == local.cacheBytes
    expect(ring.promptSnapshotBytes) == local.promptSnapshotBytes
    let retained = try XCTUnwrap(local.promptSnapshotBytes)
    let overhead = try XCTUnwrap(local.clusterOverheadBytes)
    let allocations = local.modelBytes + local.cacheBytes + retained + local.prefillBytes
    expect(local.totalBytes) == allocations + overhead
  }

  func testMetalCountsOnlyEarlierProjectionsOnTheSameRank() throws {
    let fixture = try checkpoint()
    let directory = URL(fileURLWithPath: fixture.model.path)
    let metadata = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let target = try ChatMemoryEstimate.Model.read(metadata)
    let attention = "full_attention"
    let linear = "linear_attention"
    func bytes(_ layers: [String]) throws -> Int64 {
      try ChatMemoryEstimate.queuedClusterProjections(target, length: 128, earlier: layers[...])
    }
    // Q, gate, K and V use 384 channels. GDN uses 196. Both layers project 256 MLP channels.
    expect(try bytes([])) == 0
    expect(try bytes([attention])) == 128 * 4 * (384 + 256)
    expect(try bytes([linear])) == 128 * 4 * (196 + 256)
    expect(try bytes([linear, attention])) == 128 * 4 * (196 + 384 + 512)
  }

  func testOnlyLocalLayersReserveHistoryAndProjectionBuffers() throws {
    let fixture = try checkpoint()
    let first = try fixture.estimate(ssh: ["attention"])
    let last = try fixture.estimate(ssh: ["linear"])
    let remote = try fixture.estimate(ssh: ["linear", "attention"])
    let local = try fixture.estimate()
    expect(first.modelBytes + last.modelBytes) == local.modelBytes
    expect(first.cacheBytes) == 2 * 3 * 9_728
    expect(last.cacheBytes) == 2 * 131_072
    expect(remote.cacheBytes) == 0
    expect(remote.modelBytes) == 0
    expect(remote.totalBytes) > 0
    let longer = try fixture.estimate(ssh: ["attention"], context: 512)
    expect(longer.cacheBytes) == first.cacheBytes
    expect(longer.prefillBytes) > first.prefillBytes
    expect(try fixture.estimate(ssh: ["linear"], context: 512).cacheBytes) > last.cacheBytes
    expect(try fixture.estimate(context: 2_049)).to(throwError())
  }

  func testOnlyOneWorkerBuildsFusedWeightsAtATime() throws {
    var sizes: [String: Int64] = ["model.layers.0.linear_attn.out_proj.weight": 65_536]
    for (name, rows) in ["qkv": 6_144, "z": 2_048, "b": 16, "a": 16] {
      let key = "model.layers.0.linear_attn.in_proj_" + name
      sizes[key + ".weight"] = Int64(rows) * 1_024
      sizes[key + ".scales"] = Int64(rows) * 32
      sizes[key + ".biases"] = Int64(rows) * 32
    }
    var loading = ChatMemoryEstimate.ClusterLoading()
    let weights = sizes.values.reduce(0, +)
    try loading.addRank(sizes, weightBytes: weights, cpu: false)
    try loading.addRank(sizes, weightBytes: weights, cpu: false)
    // Both workers keep a fused matrix, but only one still needs its source tensors.
    let sources: Int64 = 8_224 * (1_024 + 32 + 32)
    let fused: Int64 = 10_485_760 + 2 * 327_680
    expect(loading.padding) == 2 * (fused - sources)
    expect(loading.projectionCopies) == sources
  }

  func testLocalDecoderReadsHeadersAndCountsTheTiedEmbeddingOnce() throws {
    let fixture = try checkpoint()
    let directory = URL(fileURLWithPath: fixture.model.path)
    let pair = try fixture.estimate()
    let weights = pair.modelBytes - 33_280
    let cache: Int64 = 131_072
    func required(_ bytes: Int64, cpu: Bool) throws -> Int64 {
      try ChatMemoryEstimate.localDecodeBytes(directory: directory, cpu: cpu, cacheBytes: bytes)
    }
    expect(try required(cache, cpu: true)) == weights + cache
    expect(try required(cache, cpu: false)) == weights + cache + (65_536 - 33_280)
    expect(try required(0, cpu: true)).to(throwError())
    expect(try required(-1, cpu: false)).to(throwError())
    expect(try required(.max, cpu: true)).to(throwError())
  }

  func testClusterBufferUsesMetalAllocationGranularityOnlyOnGPU() throws {
    expect(try ChatMemoryEstimate.clusterBufferBytes(0, cpu: false)) == 0
    expect(try ChatMemoryEstimate.clusterBufferBytes(33_280, cpu: true)) == 33_280
    expect(try ChatMemoryEstimate.clusterBufferBytes(33_280, cpu: false)) == 65_536
    expect(try ChatMemoryEstimate.clusterBufferBytes(-1, cpu: true)).to(throwError())
    expect(try ChatMemoryEstimate.clusterBufferBytes(.max, cpu: false)).to(throwError())
  }

  func testMetalReservesSharedEmbeddingPaddingOnEachEndpoint() throws {
    let fixture = try checkpoint()
    let local = try fixture.estimate(cpu: false)
    let first = try fixture.estimate(cpu: false, ssh: ["attention"])
    let last = try fixture.estimate(cpu: false, ssh: ["linear"])
    // Each rank rounds a 33,280-byte tied embedding matrix to 64 KiB.
    let padding: Int64 = 65_536 - 33_280
    expect(first.allocatorPaddingBytes) == padding
    expect(last.allocatorPaddingBytes) == padding
    expect(local.allocatorPaddingBytes) == 2 * padding
    let retained = try XCTUnwrap(local.promptSnapshotBytes)
    let bytes = local.modelBytes + local.cacheBytes + retained + local.prefillBytes
    let overhead = try XCTUnwrap(local.clusterOverheadBytes)
    expect(local.totalBytes) == bytes + 2 * padding + overhead
  }
}
