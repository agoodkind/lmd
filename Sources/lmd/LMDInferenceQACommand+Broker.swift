//
//  LMDInferenceQACommand+Broker.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceQABroker")

extension LMDInferenceQACommand {
  private static let healthTimeoutSeconds = 35
  private static let healthRequestSeconds: TimeInterval = 5
  private static let attosecondsPerSecond = 1e18
  private static let healthIntervalMilliseconds = 200
  private static let healthRetryCount = 5
  private static let healthRetryDelays = (0..<healthRetryCount).map { 1 << $0 }
  private static let healthTimeout = Duration.seconds(healthTimeoutSeconds)
  private static let healthInterval = DispatchTimeInterval.milliseconds(healthIntervalMilliseconds)

  static func waitForHealth(
    _ context: InferenceContext, label: String = "health", budget: Duration = healthTimeout
  ) async throws {
    let clock = ContinuousClock()
    let deadline = clock.now + budget
    var nextAttempt = clock.now
    var retries = Self.healthRetryDelays.makeIterator()
    for await _ in InferenceProcess.ticks(every: healthInterval) {
      try Task.checkCancellation()
      _ = try InferenceProcess.checkMemory()
      if clock.now >= deadline { break }
      if clock.now < nextAttempt { continue }
      do {
        let remaining = clock.now.duration(to: deadline).components
        let seconds =
          Double(remaining.seconds) + Double(remaining.attoseconds) / attosecondsPerSecond
        if seconds <= 0 { break }
        let timeout = min(seconds, healthRequestSeconds)
        _ = try await context.exchange("/health", label: label, timeout: timeout)
        return
      } catch {
        log.debug(
          "inference.waiting_for_broker error=\(error.localizedDescription, privacy: .public)")
        if error is CancellationError || error is InferenceRunInterruption { throw error }
        guard let delay = retries.next() else { break }
        nextAttempt = clock.now + .seconds(delay)
      }
    }
    throw InferenceFailure(
      "The isolated broker did not pass its health check before its readiness deadline.")
  }

  static func verifyInBroker(
    _ broker: InferenceBroker,
    fixtures: URL,
    evidence: URL,
    suite: String,
    checkpoints: [InferenceCheckpoint] = [],
    operation: (InferenceContext) async throws -> Void
  ) async throws {
    let files = FileManager.default
    try files.createDirectory(at: evidence, withIntermediateDirectories: false)
    var running = false
    do {
      try files.createDirectory(at: broker.home, withIntermediateDirectories: true)
      try InferenceFixtures.install(fixtures: fixtures, catalog: broker.catalog, suites: [suite])
      try InferenceCheckpointManifest.link(checkpoints, into: broker.catalog)
      let context = try broker.context(fixtures: fixtures, evidence: evidence)
      running = true
      try broker.start()
      try captureBrokerSettings(broker, evidence: evidence)
      try await waitForHealth(context)
      try await operation(context)
    } catch {
      let failure = error
      if running {
        do { try captureBrokerSettings(broker, evidence: evidence) } catch {
          log.error(
            "inference.settings_report_failed error=\(error.localizedDescription, privacy: .public)"
          )
        }
        try stopBroker(broker, evidence: evidence, failure: failure)
      }
      if failure is InferenceModelCleanupFailure {
        throw InferenceFailure(failure.localizedDescription)
      }
      throw failure
    }
    try stopBroker(broker, evidence: evidence, failure: nil)
  }

  private static func captureBrokerSettings(_ broker: InferenceBroker, evidence: URL) throws {
    log.debug("inference.collecting_broker_settings label=\(broker.label, privacy: .public)")
    let files = FileManager.default
    for file in ["data/config.toml", "broker.plist"] {
      let source = broker.work.appending(path: file)
      let destination = evidence.appending(component: source.lastPathComponent)
      if files.fileExists(atPath: source.path), !files.fileExists(atPath: destination.path) {
        try files.copyItem(at: source, to: destination)
      }
    }
  }

  private static func stopBroker(_ broker: InferenceBroker, evidence: URL, failure: Error?) throws {
    do {
      if try broker.isLoaded() { try broker.stop() }
      try broker.waitForDeregistration()
    } catch {
      let cleanup = error
      do { try captureBrokerLogs(broker, evidence: evidence) } catch {
        log.error(
          "inference.broker_logs_failed error=\(error.localizedDescription, privacy: .public)")
      }
      throw InferenceWorkspaceCleanupFailure(
        "Verify that the isolated broker stopped before removing \(broker.work.path). \(cleanup.localizedDescription)",
        primary: failure)
    }
    do {
      try captureBrokerLogs(broker, evidence: evidence)
      if FileManager.default.fileExists(atPath: broker.standardError.path) {
        try FileManager.default.removeItem(at: broker.standardError)
      }
    } catch {
      let message = [failure?.localizedDescription, error.localizedDescription]
        .compactMap(\.self).joined(separator: "\n")
      if failure is InferenceWorkspaceCleanupFailure {
        throw InferenceWorkspaceCleanupFailure(error.localizedDescription, primary: failure)
      }
      if failure is InferenceRunInterruption || failure is CancellationError {
        throw InferenceRunInterruption(message)
      }
      throw InferenceFailure(message)
    }
  }

  static func finalizeWork(_ work: URL, evidence: URL) throws {
    var evidenceFailure: Error?
    do { try captureExportLogs(work: work, evidence: evidence) } catch {
      log.error(
        "inference.export_log_copy_failed error=\(error.localizedDescription, privacy: .public)")
      evidenceFailure = error
    }
    do { try removeWork(work) } catch {
      throw InferenceFailure(
        [evidenceFailure?.localizedDescription, error.localizedDescription].compactMap(\.self)
          .joined(separator: "\n"))
    }
    if let evidenceFailure { throw evidenceFailure }
  }

  private static func removeWork(_ work: URL) throws {
    let files = FileManager.default
    let retired = InferenceProcess.scratch.appending(component: ".lmd-inference-cleanup-\(UUID())")
    log.debug("inference.removing_work_directory path=\(work.path, privacy: .public)")
    try files.createDirectory(
      at: retired, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    do {
      try files.moveItem(at: work, to: retired.appending(component: "workspace"))
    } catch {
      let failure = error
      do { try files.removeItem(at: retired) } catch {
        log.error(
          "inference.staging_cleanup_failed error=\(error.localizedDescription, privacy: .public)")
      }
      throw failure
    }
    do {
      try files.removeItem(at: retired)
    } catch {
      log.error(
        "inference.remove_failed path=\(retired.path, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
      )
      // Finder can recreate directory metadata during recursive removal.
      let maximumAttempts = 5
      for _ in 0..<maximumAttempts {
        if !files.fileExists(atPath: retired.path) { return }
        let remove = Process()
        remove.executableURL = URL(fileURLWithPath: "/bin/rm")
        remove.arguments = ["-r", "--", retired.path]
        remove.standardInput = FileHandle.nullDevice
        try remove.run()
        remove.waitUntilExit()
      }
      guard !files.fileExists(atPath: retired.path) else {
        throw InferenceFailure("Cannot remove inference QA files at \(retired.path).")
      }
    }
  }

  private static func captureExportLogs(work: URL, evidence: URL) throws {
    log.debug("inference.collecting_export_logs path=\(work.path, privacy: .public)")
    var failures: [String] = []
    for source in try FileManager.default.contentsOfDirectory(
      at: work, includingPropertiesForKeys: nil)
    where source.lastPathComponent.hasPrefix("export-") && source.pathExtension == "log" {
      do {
        try FileManager.default.copyItem(
          at: source, to: evidence.appendingPathComponent(source.lastPathComponent))
      } catch {
        log.error("inference.log_copy_failed error=\(error.localizedDescription, privacy: .public)")
        failures.append("\(source.lastPathComponent). \(error.localizedDescription)")
      }
    }
    guard failures.isEmpty else { throw InferenceFailure(failures.joined(separator: "\n")) }
  }

  private static func captureBrokerLogs(_ broker: InferenceBroker, evidence: URL) throws {
    log.debug("inference.collecting_broker_log label=\(broker.label, privacy: .public)")
    let child = "Library/Application Support/io.goodkind.lmd/logs/lmd-serve.log"
    let sources = [
      "broker.log": broker.standardError,
      "swiftlm.log": broker.home.appending(path: child),
    ]
    var failures: [String] = []
    for (name, source) in sources where FileManager.default.fileExists(atPath: source.path) {
      do {
        try FileManager.default.copyItem(at: source, to: evidence.appending(component: name))
      } catch {
        log.error("inference.log_copy_failed error=\(error.localizedDescription, privacy: .public)")
        failures.append("\(name). \(error.localizedDescription)")
      }
    }
    guard failures.isEmpty else { throw InferenceFailure(failures.joined(separator: "\n")) }
  }
}
