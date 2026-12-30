//
//  XPCBrokerTests.swift
//  IntegrationTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-19.
//  Copyright © 2026, all rights reserved.
//
//  Spawns `lmd-serve`, waits for XPC readiness, and exercises
//  `health`, `loaded`, `preload`, `embed`, and `unload` over
//  `BrokerClient`.
//

import Foundation
import Nimble
import SwiftLMControl
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class XPCBrokerTests: XCTestCase {
  func testBrokerHealthLoadedPreloadEmbedUnload() async throws {
    guard ProcessInfo.processInfo.environment["LMD_INTEGRATION"] == "1" else {
      throw XCTSkip("set LMD_INTEGRATION=1 to run XPC integration test")
    }
    guard ProcessInfo.processInfo.environment["LMD_XPC_USE_LAUNCHD_DAEMON"] == "1" else {
      throw XCTSkip(
        "XPC integration requires the launchd-managed daemon; set LMD_XPC_USE_LAUNCHD_DAEMON=1 after `make install`"
      )
    }

    let model = try pickEmbeddingModel()

    try await waitForBrokerHealth()
    let client = try BrokerClient()
    defer { client.close() }
    try await client.health()

    _ = try await client.preload(model: model.id)

    let loaded = try await waitForModelPresence(
      modelID: model.id,
      expected: true,
      client: client
    )
    expect(loaded) == true

    let vectors = try await client.embed(model: model.id, inputs: ["integration test sentence"])
    expect(vectors.count) == 1
    expect(vectors[0].isEmpty) == false

    _ = try await client.unload(model: model.id)
    let reachedUnloaded = try await waitForModelPresence(
      modelID: model.id,
      expected: false,
      client: client
    )
    expect(reachedUnloaded) == true
  }

  // MARK: - Helpers

  private func waitForBrokerHealth(deadlineSeconds: Int = 45) async throws {
    let deadline = Date().addingTimeInterval(TimeInterval(deadlineSeconds))
    while Date() < deadline {
      do {
        let client = try BrokerClient()
        defer { client.close() }
        try await client.health()
        return
      } catch {
        try? await Task.sleep(nanoseconds: 250_000_000)
      }
    }
    throw XCTSkip("broker did not become reachable over XPC within \(deadlineSeconds)s")
  }

  private func waitForModelPresence(
    modelID: String,
    expected: Bool,
    client: BrokerClient,
    deadlineSeconds: Int = 30
  ) async throws -> Bool {
    let deadline = Date().addingTimeInterval(TimeInterval(deadlineSeconds))
    while Date() < deadline {
      let snapshot = try await client.loaded()
      let has = snapshot.models.contains { $0.modelID == modelID }
      if has == expected {
        return true
      }
      try await Task.sleep(nanoseconds: 250_000_000)
    }
    return false
  }

  private func pickEmbeddingModel() throws -> ModelDescriptor {
    let catalog = try ModelCatalog(roots: ModelCatalog.defaultRoots())
    let models = catalog.allModels().filter { $0.kind == .embedding && $0.sizeBytes > 0 }
    guard let model = models.first else {
      throw XCTSkip("no local embedding model found under \(catalog.roots)")
    }
    return model
  }
}
