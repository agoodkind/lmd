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
  static func verifyInBroker(
    _ broker: InferenceBroker,
    fixtures: URL,
    evidence: URL,
    suite: String,
    operation: (InferenceContext) async throws -> Void
  ) async throws {
    let files = FileManager.default
    try files.createDirectory(at: evidence, withIntermediateDirectories: false)
    var running = false
    do {
      try files.createDirectory(at: broker.home, withIntermediateDirectories: true)
      try InferenceFixtures.install(fixtures: fixtures, catalog: broker.catalog, suites: [suite])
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
    do { try captureBrokerLogs(broker, evidence: evidence) } catch {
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
      "broker.log": broker.work.appending(component: "broker.log"),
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
