//
//  ExpertMemoryEstimateTests.swift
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

final class ExpertMemoryEstimateTests: XCTestCase {
  private func storage(_ stream: Int64 = 900, workspace: Int64 = 200) throws
    -> ChatMemoryEstimate.ExpertStorage
  {
    let data = Data(
      """
      {"streamed_bytes":\(stream),"cache_limit_bytes":100,"workspace_bytes":\(workspace)}
      """.utf8)
    return try JSONDecoder().decode(ChatMemoryEstimate.ExpertStorage.self, from: data)
  }

  func testGGUFReservesRowDecodingForEachSlotAtTheCurrentBatchWidth() throws {
    let workspace = ChatMemoryEstimate.GGUFWorkspace(
      float32Attention: false,
      float32Output: false,
      outputCasts: 0,
      layerCasts: 0,
      image: nil
    ) { tokens in
      tokens * 1_024
    }
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.dense,
      modelBytes: 1_000,
      contextLength: 17,
      gguf: workspace,
      options: ChatLoadOptions(prefillSize: 4, parallel: 2))
    // Each slot keeps a 128-byte FP16 activation alongside each decoded row.
    expect(estimate.prefillBytes) == 9_216
    expect(estimate.decodeBytes) == 2_304
    expect(estimate.totalBytes) == 1_000 + estimate.cacheBytes + estimate.prefillBytes
  }

  func testOnlyStreamedTensorBytesLeaveTheResidentBudget() throws {
    let options = ChatLoadOptions(streamExperts: true, promptCacheEntries: 2)
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny", sizeBytes: 1_000)
    let ordinary = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.hybrid, modelBytes: target.sizeBytes, contextLength: 9)
    let streamed = try ChatMemoryEstimate.estimateStreaming(
      metadata: ChatMemoryFixtures.hybrid,
      modelBytes: target.sizeBytes,
      contextLength: 9,
      options: options
    ) {
      try self.storage()
    }
    expect(streamed.modelBytes) == 100
    expect(streamed.cacheBytes) == ordinary.cacheBytes
    expect(streamed.prefillBytes) == ordinary.prefillBytes
    expect(streamed.decodeBytes) == ordinary.decodeBytes
    // Each prompt saves eight 64-byte rows and 840 bytes of recurrent state.
    expect(streamed.promptSnapshotBytes) == 2_704
    expect(streamed.historySnapshotBytes) == 6_720
    let snapshots = 2_704 + 6_720
    let expected = ordinary.totalBytes - 900 + 100 + 200 + Int64(snapshots)
    let config = ModelLoadConfig(chat: options, memoryEstimate: streamed)
    expect(config.reservationBytes(for: target)) == expected
    expect(config.chatContextLength) == 9
    let data = try JSONEncoder().encode(config)
    let restored = try JSONDecoder().decode(ModelLoadConfig.self, from: data)
    expect(restored) == config
    expect(restored.memoryEstimate?.expertStreaming?.workspaceBytes) == 200
  }

  func testStreamingRequiresAValidLayoutAndContextBudget() throws {
    let options = ChatLoadOptions(streamExperts: true)
    expect(
      try ChatMemoryEstimate.estimate(
        metadata: ChatMemoryFixtures.hybrid, modelBytes: 1_000, contextLength: 9, options: options)
    ).to(throwError())
    func estimate(
      _ metadata: Data, _ storage: ChatMemoryEstimate.ExpertStorage, _ length: Int?
    ) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimateStreaming(
        metadata: metadata,
        modelBytes: 1_000,
        contextLength: length,
        options: options
      ) {
        storage
      }
    }
    let plan = try storage()
    expect(try estimate(ChatMemoryFixtures.hybrid, plan, nil)).to(throwError())
    expect(try estimate(ChatMemoryFixtures.dense, plan, 9)).to(throwError())
    let excessive = try storage(1_001)
    expect(try estimate(ChatMemoryFixtures.hybrid, excessive, 9)).to(throwError())
    let overflow = try storage(workspace: .max)
    expect(try estimate(ChatMemoryFixtures.hybrid, overflow, 9)).to(throwError())
  }
}
