//
//  BenchCompatibilityTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import Synchronization
import XCTest

@testable import SwiftLMRuntime

final class BenchCompatibilityTests: XCTestCase {
  private final class LegacyBackend: BenchBackend {
    let clock = Mutex(ContinuousClock.now)

    func loadIfNeeded(_: BenchModelSpec) {
      // The response does not require model setup.
    }

    func runChat(
      model _: BenchModelSpec,
      variant _: BenchVariant,
      systemPrompt: String,
      userContent _: String,
      timeout _: TimeInterval
    ) -> Data {
      clock.withLock { $0 = $0.advanced(by: .seconds(2)) }
      return Data(systemPrompt.utf8)
    }

    func unload(_: BenchModelSpec) {
      // The response does not require a server process.
    }
  }

  func testLegacyBackendPreservesBytesAndProgressWithoutTokenCounts() async throws {
    let model = BenchModelSpec(id: "legacy")
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    try Data("raw".utf8).write(to: root.appendingPathComponent("a.txt"))
    let config = BenchConfig(
      promptsDir: root.path,
      resultsDir: root.appendingPathComponent("results").path,
      models: [model],
      variants: [BenchVariant(name: "chat", promptGlob: "*.txt")])
    let backend = LegacyBackend()
    let events = Mutex<[BenchEvent]>([])
    let runner = BenchOrchestrator(
      config: config,
      backend: backend,
      now: { backend.clock.withLock { $0 } },
      events: { event in events.withLock { $0.append(event) } })
    let summary = Mutex<BenchModelMetrics?>(nil)
    runner.measurements = { measurement in
      switch measurement {
      case .cellFinished:
        fail("The backend did not supply chat measurements.")
      case .modelFinished(_, let metrics):
        summary.withLock { $0 = metrics }
      }
    }
    let counts = await runner.run()
    expect(counts.completed) == 1
    let recorded = events.withLock { $0 }
    guard recorded.count == 6,
      case let .cellFinished(cell, elapsed, bytes) = recorded[3],
      case .modelFinished(let finished) = recorded[4]
    else {
      fail("Expected cell and model completion events.")
      return
    }
    expect(finished) == model
    expect(elapsed) == 2
    expect(bytes) == 3
    let path = cell.resultPath(under: config.resultsDir)
    expect(try Data(contentsOf: URL(fileURLWithPath: path))) == Data("raw".utf8)
    let metrics = try XCTUnwrap(summary.withLock { $0 })
    expect(metrics.completionTokens) == nil
    expect(metrics.outputTokensPerSecond) == nil
  }
}
