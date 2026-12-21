//
//  ClusterGenerationTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class ClusterGenerationTests: XCTestCase {
  func testRejectsOversizedFramesBeforeReadingPayloads() throws {
    let prefix = try ClusterFrame.prefix(for: 513)
    expect(try ClusterFrame.length(from: prefix)) == 513
    expect(try ClusterFrame.length(from: Data(repeating: 255, count: 8))).to(throwError())
    expect(try ClusterFrame.length(from: prefix.dropLast())).to(throwError())
    expect(try ClusterFrame.prefix(for: Int.max)).to(throwError())
    expect(try ClusterFrame.prefix(for: 0)).to(throwError())
  }

  func testCheckpointMatchesAcrossPathsAndDetectsAChangedWeight() throws {
    func checkpoint(_ path: String, byte: UInt8, reverse: Bool) throws -> Data {
      var shards = ["model-1.safetensors", "model-2.safetensors"].map { name in
        URL(fileURLWithPath: path).appendingPathComponent(name)
      }
      if reverse { shards.reverse() }
      return try ClusterCheckpoint.digest(configuration: Data([1]), shards: shards) { file, add in
        add(Data([0]))
        add(Data([file.lastPathComponent == "model-1.safetensors" ? byte : 1]))
      }
    }
    let first = try checkpoint("/local", byte: 3, reverse: false)
    expect(try checkpoint("/peer", byte: 3, reverse: true)) == first
    expect(try checkpoint("/peer", byte: 4, reverse: true)) != first
  }

  func testReplacingShardAfterHashingDoesNotChangeTheBytesUsedByTheWorker() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).safetensors")
    let original = Data(repeating: 3, count: 1_048_577)
    let replacement = Data(repeating: 4, count: original.count)
    try original.write(to: url)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    let config = Data([1])
    let expected = try ClusterCheckpoint.digest(configuration: config, shards: [url]) { _, add in
      add(original)
    }
    var mappings = 0
    var retained: Data?
    let digest = try ClusterCheckpoint.digest(
      configuration: config,
      shards: [url],
      mapShard: { file in
        mappings += 1
        return try Data(contentsOf: file, options: .alwaysMapped)
      },
      loadShard: { mapped in
        try replacement.write(to: url, options: .atomic)
        retained = mapped
      }
    )
    expect(mappings) == 1
    expect(digest) == expected
    expect(try Data(contentsOf: url)) == replacement
    expect(retained) == original
  }

  func testAllRemoteWorkersMustMatchTheCoordinatorBeforeGeneration() throws {
    func digest(_ weight: UInt8, generation: UInt8 = 1) throws -> Data {
      try ClusterCheckpoint.digest(
        configuration: Data([1]),
        shards: [URL(fileURLWithPath: "/model.safetensors")],
        generationConfiguration: Data([generation])
      ) { _, add in add(Data([weight])) }
    }
    let worker = try digest(2)
    try ClusterCheckpoint.verify(worker: worker, hasLocalWorker: false) { try digest(2) }
    expect(try ClusterCheckpoint.verify(worker: worker, hasLocalWorker: false) { try digest(3) })
      .to(throwError())
    expect(
      try ClusterCheckpoint.verify(worker: worker, hasLocalWorker: false) {
        try digest(2, generation: 3)
      }
    ).to(throwError())
    try ClusterCheckpoint.verify(worker: worker, hasLocalWorker: true) {
      fail("Local workers already computed the checkpoint digest.")
      return Data()
    }
  }

  func testOnlyGeneratedStopTokensEndTheSession() throws {
    var generation = try ClusterGeneration(
      prompt: [1, 2], maximum: 5, contextLength: 8, vocabularySize: 10, stopTokens: [2, 9])
    expect(generation.input) == [1, 2]
    try generation.accept(6)
    expect(generation.input) == [6]
    expect(generation.position) == 2
    try generation.accept(9)
    expect(generation.input.isEmpty) == true
    expect(generation.generatedTokens) == [6]
    expect(generation.stopToken) == 9
    expect(try generation.accept(1)).to(throwError())
  }

  func testGenerationCountsTheReusedPrefixAgainstTheContextLimit() throws {
    func start(_ count: Int) throws -> ClusterGeneration {
      try ClusterGeneration(
        prompt: [1, 2, 3],
        maximum: 5,
        contextLength: 4,
        vocabularySize: 8,
        stopTokens: [],
        cachedTokens: count)
    }
    var generation = try start(2)
    expect(generation.input) == [3]
    expect(generation.position) == 2
    try generation.accept(5)
    expect(generation.position) == 3
    try generation.accept(6)
    expect(generation.generatedTokens) == [5, 6]
    expect(generation.input.isEmpty) == true
    expect(try start(3)).to(throwError())
    expect(try start(-1)).to(throwError())
  }

  func testStopsAtTheDecodeOrContextLimit() throws {
    for (maximum, context) in [(1, 4), (5, 2)] {
      var generation = try ClusterGeneration(
        prompt: [1, 2], maximum: maximum, contextLength: context, vocabularySize: 8, stopTokens: [])
      try generation.accept(4)
      expect(generation.generatedTokens) == [4]
      expect(generation.input.isEmpty) == true
      expect(generation.stopToken) == nil
    }
  }

  func testRebalancingUsesDecodeCostAndRespectsCapacity() throws {
    let request = LayerPartitionRequest(
      peers: [.init(id: "slow", availableBytes: 8), .init(id: "fast", availableBytes: 8)],
      layerBytes: [2, 2, 2, 2],
      firstOverheadBytes: 0,
      lastOverheadBytes: 0
    )
    let initial = try request.plan()
    expect(initial.assignments.map(\.usedBytes)) == [4, 4]
    var timings = initial.assignments.map { ClusterTiming(assignment: $0, setupMS: 10) }
    expect(try request.plan(using: timings)).to(throwError())
    timings[0].record(prompt: false, elapsedMS: 7, computeMS: 6)
    timings[1].record(prompt: false, elapsedMS: 3, computeMS: 2)
    let adjusted = try request.plan(using: timings)
    expect(adjusted.assignments.map(\.usedBytes)) == [2, 6]
    let restricted = LayerPartitionRequest(
      peers: [.init(id: "slow", availableBytes: 8), .init(id: "fast", availableBytes: 4)],
      layerBytes: [2, 2, 2, 2],
      firstOverheadBytes: 0,
      lastOverheadBytes: 0
    )
    let bounded = try restricted.plan(using: timings)
    expect(bounded.assignments.map(\.usedBytes)) == [4, 4]
  }
}
