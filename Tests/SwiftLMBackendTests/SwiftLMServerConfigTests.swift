//
//  SwiftLMServerConfigTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMBackend

final class SwiftLMServerConfigTests: XCTestCase {
  func testConfigDefaults() {
    let c = SwiftLMServerConfig(binaryPath: "/usr/bin/true")
    expect(c.host) == "localhost"
    expect(c.port) == 5_413
    expect(c.logFilePath) == nil
    expect(c.readyTimeout) == 300
  }

  func testConfigPreservesCustomValues() {
    let c = SwiftLMServerConfig(
      binaryPath: "/tmp/swiftlm",
      host: "[::1]",
      port: 5_500,
      logFilePath: "/tmp/swiftlm.log",
      readyTimeout: 120
    )
    expect(c.binaryPath) == "/tmp/swiftlm"
    expect(c.host) == "[::1]"
    expect(c.port) == 5_500
    expect(c.logFilePath) == "/tmp/swiftlm.log"
    expect(c.readyTimeout) == 120
  }

  func testRenderedPromptLimitUsesTheSmallerBudgetWithoutShorteningTheContext() {
    let automatic = SwiftLMServerConfig(binaryPath: "/server")
    expect(automatic.contextArguments(size: nil)).to(beEmpty())
    expect(automatic.contextArguments(size: 2_048)) == [
      "--ctx-size", "2048", "--generation-prompt-limit", "2048",
    ]

    let explicit = SwiftLMServerConfig(binaryPath: "/server", promptLimit: 4_096)
    expect(explicit.contextArguments(size: nil)) == ["--generation-prompt-limit", "4096"]
    expect(explicit.contextArguments(size: 2_048)) == automatic.contextArguments(size: 2_048)
    expect(explicit.contextArguments(size: 8_192)) == [
      "--ctx-size", "8192", "--generation-prompt-limit", "4096",
    ]
  }

  func testStartThrowsWhenBinaryMissing() {
    let server = SwiftLMServer(
      model: "/tmp/nonexistent",
      config: SwiftLMServerConfig(binaryPath: "/definitely/does/not/exist/swiftlm")
    )
    expect { try server.start() }
      .to(throwError(SwiftLMServerError.binaryNotFound("/definitely/does/not/exist/swiftlm")))
    expect(server.isRunning) == false
  }

  func testReadinessReportsAnExitedChildWithoutWaitingForTheDeadline() throws {
    let model = "/tmp/model"
    let server = SwiftLMServer(
      model: model,
      config: SwiftLMServerConfig(binaryPath: "/usr/bin/true")
    )
    try server.start()
    defer { server.terminateNow() }
    let child = try XCTUnwrap(server.process)
    child.waitUntilExit()

    expect { try server.requireReady() }
      .to(throwError(SwiftLMServerError.exitedBeforeReady(model: model)))
    expect(server.waitReady()) == false
  }

  func testStartCreatesMissingLogDirectory() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("lmd-swiftlm-server-tests-\(UUID().uuidString)")
    defer {
      try? FileManager.default.removeItem(at: directory)
    }
    let logPath =
      directory
      .appendingPathComponent("nested")
      .appendingPathComponent("swiftlm.log")
      .path
    let server = SwiftLMServer(
      model: "/tmp/model",
      config: SwiftLMServerConfig(
        binaryPath: "/usr/bin/true",
        logFilePath: logPath
      )
    )

    try server.start()
    server.stop()

    expect(FileManager.default.fileExists(atPath: logPath)) == true
  }

  func testPortConflictUsesAFreshPortAndOneStartupDeadline() throws {
    let start = ContinuousClock.now
    var now = start
    var ports = [5_001, 5_002].makeIterator()
    var attempts: [Int] = []
    var deadlines: [ContinuousClock.Instant] = []
    let child = try SwiftLMServer.startOnFreshPort(
      model: "fixture",
      timeout: 10,
      now: { now },
      reservePort: { try XCTUnwrap(ports.next()) },
      launch: { port, deadline in
        attempts.append(port)
        deadlines.append(deadline)
        if port == 5_001 {
          now += .seconds(3)
          throw SwiftLMServerError.portConflict(port: port)
        }
        return SwiftLMServer(
          model: "fixture", config: SwiftLMServerConfig(binaryPath: "/usr/bin/true", port: port))
      })
    expect(child.config.port) == 5_002
    expect(attempts) == [5_001, 5_002]
    expect(deadlines) == [start + .seconds(10), start + .seconds(10)]
  }

  func testFreshPortRetryStopsOnOrdinaryExitDeadlineAndRetryLimit() {
    let start = ContinuousClock.now
    let conflict = SwiftLMServerError.portConflict(port: 5_001)
    let timeout = SwiftLMServerError.readyTimeout(model: "fixture", seconds: 10)
    let exit = SwiftLMServerError.exitedBeforeReady(model: "fixture")
    for (failure, elapsed, expected, limit) in [
      (exit, 0, exit, 1),
      (conflict, 10, timeout, 1),
      (conflict, 0, conflict, 3),
    ] {
      var now = start
      var attempts = 0
      expect {
        try SwiftLMServer.startOnFreshPort(
          model: "fixture",
          timeout: 10,
          now: { now },
          reservePort: { 5_001 },
          launch: { _, _ in
            attempts += 1
            now += .seconds(elapsed)
            throw failure
          })
      }.to(throwError(expected))
      expect(attempts) == limit
    }
  }

  func testCanceledStartupDoesNotReserveASecondPort() async {
    let attempts = await Task {
      var reservations = 0
      expect {
        try SwiftLMServer.startOnFreshPort(
          model: "fixture",
          reservePort: {
            reservations += 1
            return 5_001
          },
          launch: { port, _ in
            withUnsafeCurrentTask { $0?.cancel() }
            throw SwiftLMServerError.portConflict(port: port)
          })
      }.to(throwError(errorType: CancellationError.self))
      return reservations
    }.value
    expect(attempts) == 1
  }
}
