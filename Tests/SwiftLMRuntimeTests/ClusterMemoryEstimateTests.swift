//
//  ClusterMemoryEstimateTests.swift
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

final class ClusterMemoryEstimateTests: XCTestCase {
  private struct Tensor: Encodable {
    let dtype = "F32"
    let shape: [Int]
    let dataOffsets: [Int]
  }

  private func checkpoint(qwen3: Bool = false) throws -> ModelDescriptor {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let family = qwen3 ? "qwen3" : "llama"
    let width = qwen3 ? 16 : 8
    let metadata = """
      {
        "model_type":"\(family)","hidden_size":16,"num_hidden_layers":2,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":\(width),"intermediate_size":32,
        "vocab_size":24,"max_position_embeddings":2048,"rms_norm_eps":0.00001,
        "rope_theta":10000,"tie_word_embeddings":true,"hidden_act":"silu"
      }
      """
    try Data(metadata.utf8).write(to: directory.appendingPathComponent("config.json"))
    var fields: [String: Tensor] = [:]
    var offset = 0
    func add(_ name: String, _ shape: [Int]) {
      let end = offset + shape.reduce(MemoryLayout<Float>.size, *)
      fields[name + ".weight"] = Tensor(shape: shape, dataOffsets: [offset, end])
      offset = end
    }
    add("model.embed_tokens", [24, 16])
    add("model.norm", [16])
    for index in 0...1 {
      let root = "model.layers.\(index)."
      add(root + "input_layernorm", [16])
      add(root + "post_attention_layernorm", [16])
      if qwen3 {
        add(root + "self_attn.q_norm", [width])
        add(root + "self_attn.k_norm", [width])
      }
      add(root + "self_attn.q_proj", [2 * width, 16])
      add(root + "self_attn.k_proj", [width, 16])
      add(root + "self_attn.v_proj", [width, 16])
      add(root + "self_attn.o_proj", [16, 2 * width])
      add(root + "mlp.gate_proj", [32, 16])
      add(root + "mlp.up_proj", [32, 16])
      add(root + "mlp.down_proj", [16, 32])
    }
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    let header = try encoder.encode(fields)
    let length = UInt64(header.count).littleEndian
    let data = withUnsafeBytes(of: length) { Data($0) } + header + Data(count: offset)
    try data.write(to: directory.appendingPathComponent("model.safetensors"))
    return ModelDescriptor(id: "tiny", displayName: "tiny", path: directory.path)
  }

  private func plan(layer: Int64 = 9_344, budget: Int64 = 10_880, single: Bool = false) throws
    -> Data
  {
    let first = LayerPartitionRequest.Peer(id: "first", availableBytes: single ? .max : budget)
    let last = LayerPartitionRequest.Peer(id: "last", availableBytes: 10_944)
    let request = LayerPartitionRequest(
      peers: single ? [first] : [first, last],
      layerBytes: [layer, layer],
      firstOverheadBytes: 1_536,
      lastOverheadBytes: single ? 64 : 1_600)
    return try JSONEncoder().encode(request)
  }

  func testOptionsRoundTripAndEnforceHostArgumentAndGenerationLimits() throws {
    let config = ClusterLoadOptions(
      plan: try plan(),
      cpu: true,
      ssh: ["last"],
      sshConfig: "/private/config",
      sshExecutable: "/opt/lmd",
      peerModel: ["last=/model"],
      maxTokens: 12,
      stopToken: [3])
    let options = ChatLoadOptions(cluster: config)
    try options.validateCluster()
    let data = try JSONEncoder().encode(options)
    expect(try JSONDecoder().decode(ChatLoadOptions.self, from: data)) == options
    let defaults = try JSONDecoder().decode(ChatLoadOptions.self, from: Data("{}".utf8))
    expect(defaults.cluster) == nil
    expect(try ChatLoadOptions(parallel: 1, cluster: config).validateCluster()).to(throwError())
    let oversized = Data(repeating: 32, count: ClusterLoadOptions.maximumPlanBytes + 1)
    let longPath = "/" + String(repeating: "a", count: ClusterLoadOptions.maximumArgumentBytes)
    for invalid in [
      ClusterLoadOptions(plan: oversized),
      ClusterLoadOptions(plan: config.plan, ssh: ["first"], sshConfig: longPath),
      ClusterLoadOptions(plan: config.plan, ring: true, ssh: ["last"]),
      ClusterLoadOptions(plan: config.plan, sshExecutable: "/opt/lmd"),
      ClusterLoadOptions(plan: config.plan, maxTokens: Int.max),
      ClusterLoadOptions(plan: config.plan, stopToken: [-1]),
    ] {
      expect(try ChatLoadOptions(cluster: invalid).validateCluster()).to(throwError())
    }
  }

  func testLocalAndRingRanksReserveTwoActiveAndTwoRetainedPrompts() throws {
    let model = try checkpoint()
    let data = try plan()
    let local = try ChatMemoryEstimate.estimateCluster(
      model: model, options: .init(plan: data, cpu: true), contextLength: 128)
    let ring = try ChatMemoryEstimate.estimateCluster(
      model: model, options: .init(plan: data, cpu: true, ring: true), contextLength: 128)
    expect(local.modelBytes) == 21_824
    expect(local.parallel) == 2
    // Two layers, 256 rows and eight FP32 elements each for keys and values.
    expect(local.cacheBytes) == 65_536
    expect(local.promptSnapshotBytes) == 65_536
    expect(ring.modelBytes) == local.modelBytes
    expect(ring.parallel) == 2
    expect(ring.cacheBytes) == local.cacheBytes
    expect(ring.promptSnapshotBytes) == local.promptSnapshotBytes
    expect(local.prefillBytes) > ring.prefillBytes
    let runtime: Int64 = 2 * 16 * 1_048_576
    expect(local.clusterOverheadBytes) == runtime
    expect(ring.clusterOverheadBytes) == runtime + 2 * 32 * 1_048_576
    expect(local.totalBytes) == local.modelBytes + runtime + 131_072 + local.prefillBytes
    let single = try ChatMemoryEstimate.estimateCluster(
      model: model, options: .init(plan: plan(single: true)), contextLength: nil)
    expect(single.modelBytes) == 20_288
    expect(single.contextLength) == 2_048
  }

  func testQwen3ReservesWiderQueriesAndExplicitKeyValueHeads() throws {
    let model = try checkpoint(qwen3: true)
    // Each layer adds 768 projection weights and two 16-element head norms.
    let layout = try plan(layer: 12_544, single: true)
    let estimate = try ChatMemoryEstimate.estimateCluster(
      model: model, options: .init(plan: layout, cpu: true), contextLength: 128)
    expect(estimate.modelBytes) == 26_688
    expect(estimate.cacheBytes) == 65_536
    expect(estimate.promptSnapshotBytes) == 131_072
    let reference = try ChatMemoryEstimate.estimateCluster(
      model: checkpoint(), options: .init(plan: plan(single: true), cpu: true), contextLength: 128)
    expect(estimate.prefillBytes) > reference.prefillBytes
  }

  func testSSHPlacementReservesOnlyLocalWeightsAndAttentionState() throws {
    let model = try checkpoint()
    let data = try plan()
    let mixed = try ChatMemoryEstimate.estimateCluster(
      model: model, options: .init(plan: data, ssh: ["last"]), contextLength: 128)
    expect(mixed.clusterOverheadBytes) == 160 * 1_048_576
    expect(mixed.modelBytes) == 10_880
    expect(mixed.cacheBytes) == 32_768
    expect(mixed.promptSnapshotBytes) == 32_768
    let remote = try ChatMemoryEstimate.estimateCluster(
      model: model, options: .init(plan: data, ssh: ["first", "last"]), contextLength: 128)
    expect(remote.clusterOverheadBytes) == 0
    expect(remote.modelBytes) == 0
    expect(remote.cacheBytes) == 0
    expect(remote.promptSnapshotBytes) == 0
    expect(remote.prefillBytes) > Int64(ClusterLoadOptions.maximumLineBytes)
    expect(remote.totalBytes) < mixed.totalBytes
  }

  func testRejectsStaleLayerSizesInsufficientBudgetsAndInvalidTransports() throws {
    let model = try checkpoint()
    let data = try plan()
    let invalid = [
      ClusterLoadOptions(plan: try plan(layer: 9_343)),
      ClusterLoadOptions(plan: try plan(budget: 10_879)),
      ClusterLoadOptions(plan: try plan(single: true), ring: true),
      ClusterLoadOptions(plan: data, ssh: ["missing"]),
      ClusterLoadOptions(plan: data, ssh: ["last", "last"]),
      ClusterLoadOptions(plan: data, ssh: ["last"], sshExecutable: "relative"),
      ClusterLoadOptions(plan: data, ssh: ["last"], peerModel: ["first=/model"]),
      ClusterLoadOptions(plan: data, maxTokens: 129),
      ClusterLoadOptions(plan: data, stopToken: [24]),
    ]
    for options in invalid {
      expect(
        try ChatMemoryEstimate.estimateCluster(
          model: model, options: options, contextLength: 128)
      ).to(throwError())
    }
    expect(
      try ChatMemoryEstimate.estimateCluster(
        model: model, options: .init(plan: data), contextLength: 2_049)
    ).to(throwError())
  }
}
