//
//  LMDInferenceQACommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Darwin
import Foundation

private let log = AppLogger.logger(category: "InferenceQA")

struct LMDInferenceQACommand: AsyncParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "inference",
    abstract: "Verify reduced inference checkpoints with an isolated broker.")

  @Option(name: .long, help: "LMD checkout containing the prepared sources and staged products.")
  var root = "."

  @Option(name: .customLong("configuration"), help: "Staged build configuration, Debug or Release.")
  var buildConfiguration = "Debug"

  @Option(name: .long, help: "Repeat for each suite. Omit to run all suites.")
  var suite: [String] = []

  @Flag(name: .long, help: "List the available suites.")
  var listSuites = false

  private static let suites = [
    "lifecycle", "architectures", "cluster", "draft", "embeddings", "experts", "media", "mtp",
    "speech",
  ]

  private static let healthTimeoutSeconds = 35
  private static let healthRequestSeconds: TimeInterval = 5
  private static let attosecondsPerSecond = 1e18
  private static let healthIntervalMilliseconds = 200
  private static let healthRetryCount = 5
  private static let healthRetryDelays = (0..<healthRetryCount).map { 1 << $0 }
  private static let healthTimeout = Duration.seconds(healthTimeoutSeconds)
  private static let healthInterval = DispatchTimeInterval.milliseconds(healthIntervalMilliseconds)

  mutating func run() async throws {
    if listSuites {
      FileHandle.standardOutput.write(Data((Self.suites.joined(separator: "\n") + "\n").utf8))
      return
    }
    let requested = suite.isEmpty ? Self.suites : suite
    guard requested.allSatisfy(Self.suites.contains), Set(requested).count == requested.count else {
      throw ValidationError("Select distinct suites listed by lmd qa inference --list-suites.")
    }
    let selection = Self.suites.filter(requested.contains)
    guard ["Debug", "Release"].contains(buildConfiguration) else {
      throw ValidationError("Select Debug or Release.")
    }
    let repository = URL(fileURLWithPath: root, isDirectory: true).standardizedFileURL
    let evidence = try Self.makeDirectory("lmd-inference-results")
    FileHandle.standardOutput.write(Data((evidence.path + "\n").utf8))
    let config = buildConfiguration
    let run = Task {
      let monitor = InferenceMemory()
      do {
        try await monitor.watch {
          try await Self.verify(
            repository: repository,
            evidence: evidence,
            configuration: config,
            selection: selection)
        }
      } catch {
        try await Self.saveRunResult(monitor, error: error, evidence: evidence)
        throw error
      }
      try await Self.saveRunResult(monitor, error: nil, evidence: evidence)
    }
    let restoreSignals: [() -> Void] = [SIGINT, SIGTERM].map { number in
      let previous = signal(number) { _ in
        // Dispatch cancels verification outside the signal handler.
      }
      let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
      source.setEventHandler { run.cancel() }
      source.activate()
      return {
        source.cancel()
        signal(number, previous)
      }
    }
    defer {
      for restore in restoreSignals { restore() }
    }
    try await withTaskCancellationHandler {
      try await run.value
    } onCancel: {
      run.cancel()
    }
  }

  private static func makeDirectory(_ prefix: String) throws -> URL {
    let path = InferenceProcess.scratch.appendingPathComponent("\(prefix)-\(UUID().uuidString)")
    try FileManager.default.createDirectory(
      at: path, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    return path
  }

  private static func verify(
    repository: URL, evidence: URL, configuration: String, selection: [String]
  ) async throws {
    let work = InferenceProcess.scratch.appendingPathComponent("lmd-inference-\(UUID())")
    let broker = try InferenceBroker(root: repository, work: work, configuration: configuration)
    try FileManager.default.createDirectory(
      at: work, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    do {
      try await verifyInBroker(
        broker, evidence: evidence, configuration: configuration, selection: selection)
    } catch {
      let failure = error
      do { try finalizeWork(broker, evidence: evidence) } catch {
        throw InferenceFailure(
          "\(failure.localizedDescription) Cleanup failed. \(error.localizedDescription)")
      }
      throw failure
    }
    try finalizeWork(broker, evidence: evidence)
  }

  private static func verifyInBroker(
    _ broker: InferenceBroker, evidence: URL, configuration: String, selection: [String]
  ) async throws {
    try InferenceEvidence.capture(root: broker.root, products: broker.products, evidence: evidence)
    let selectedSuites = Set(selection)
    let fixtures = try InferenceFixtures.generate(
      root: broker.root, work: broker.work, configuration: configuration, suites: selectedSuites)
    try InferenceFixtures.install(
      fixtures: fixtures, catalog: broker.catalog, suites: selectedSuites)
    let context = try broker.context(fixtures: fixtures, evidence: evidence)
    do {
      try broker.start()
      for file in ["data/config.toml", "broker.plist"] {
        let source = broker.work.appending(path: file)
        try FileManager.default.copyItem(
          at: source, to: evidence.appending(component: source.lastPathComponent))
      }
      try await waitForHealth(context)
      try await verifySuites(selection, context: context, broker: broker)
    } catch {
      do {
        if broker.isLoaded() { try broker.stop() }
        try captureBrokerLog(broker, evidence: evidence)
      } catch {
        log.error(
          "inference.broker_cleanup_failed error=\(error.localizedDescription, privacy: .public)")
      }
      throw error
    }
    try broker.stop()
    try captureBrokerLog(broker, evidence: evidence)
  }

  private static func finalizeWork(_ broker: InferenceBroker, evidence: URL) throws {
    try captureExportLogs(work: broker.work, evidence: evidence)
    guard !broker.isLoaded() else {
      throw InferenceFailure("The isolated broker is active. Its files are at \(broker.work.path).")
    }
    let files = FileManager.default
    let retired = InferenceProcess.scratch.appending(component: ".lmd-inference-cleanup-\(UUID())")
    log.debug("inference.removing_work_directory path=\(broker.work.path, privacy: .public)")
    try files.moveItem(at: broker.work, to: retired)
    do {
      try files.removeItem(at: retired)
    } catch {
      log.error(
        "inference.remove_failed path=\(retired.path, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
      )
      let remove = Process()
      remove.executableURL = URL(fileURLWithPath: "/bin/rm")
      remove.arguments = ["-r", "--", retired.path]
      remove.standardInput = FileHandle.nullDevice
      try remove.run()
      remove.waitUntilExit()
      guard remove.terminationStatus == 0, !files.fileExists(atPath: retired.path) else {
        throw InferenceFailure("Cannot remove inference QA files at \(retired.path).")
      }
    }
  }

  private static func captureExportLogs(work: URL, evidence: URL) throws {
    log.debug("inference.collecting_export_logs path=\(work.path, privacy: .public)")
    for source in try FileManager.default.contentsOfDirectory(
      at: work, includingPropertiesForKeys: nil)
    where source.lastPathComponent.hasPrefix("export-") && source.pathExtension == "log" {
      try FileManager.default.copyItem(
        at: source, to: evidence.appendingPathComponent(source.lastPathComponent))
    }
  }

  private static func captureBrokerLog(_ broker: InferenceBroker, evidence: URL) throws {
    log.debug("inference.collecting_broker_log label=\(broker.label, privacy: .public)")
    let source = broker.work.appendingPathComponent("broker.log")
    if FileManager.default.fileExists(atPath: source.path) {
      try FileManager.default.copyItem(
        at: source, to: evidence.appendingPathComponent("broker.log"))
    }
  }

  static func waitForHealth(
    _ context: InferenceContext, label: String = "health", budget: Duration = healthTimeout
  ) async throws {
    let clock = ContinuousClock()
    let deadline = clock.now + budget
    var nextAttempt = clock.now
    var retries = Self.healthRetryDelays.makeIterator()
    for await _ in InferenceProcess.ticks(every: healthInterval) {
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
        if error is CancellationError { throw error }
        guard let delay = retries.next() else { break }
        nextAttempt = clock.now + .seconds(delay)
      }
    }
    throw InferenceFailure(
      "The isolated broker did not pass its health check before its readiness deadline.")
  }

  private struct SuiteResult: Codable {
    let suite: String
    let elapsedSeconds: Double
    let minimumAvailableBytes: Int64?
    let failure: String?
  }

  private struct RunResult: Codable {
    let memory: InferenceMemory.Samples
    let failure: String?
  }

  private static func saveRunResult(
    _ monitor: InferenceMemory, error: Error?, evidence: URL
  ) async throws {
    let report = RunResult(memory: await monitor.samples, failure: error?.localizedDescription)
    try JSONEncoder().encode(report).write(
      to: evidence.appendingPathComponent("run-result.json"), options: .atomic)
  }

  private static func verifySuites(
    _ selection: [String], context: InferenceContext, broker: InferenceBroker
  ) async throws {
    let monitor = InferenceMemory()
    var active = context
    for name in selection {
      let start = Date()
      let current = active
      do {
        active = try await monitor.watch {
          try await runSuite(name, context: current, broker: broker)
        }
      } catch {
        try await saveResult(name, from: start, monitor: monitor, error: error, context: context)
        throw error
      }
      try await saveResult(name, from: start, monitor: monitor, error: nil, context: context)
      log.notice("inference.suite_passed suite=\(name, privacy: .public)")
    }
  }

  private static func saveResult(
    _ name: String,
    from start: Date,
    monitor: InferenceMemory,
    error: Error?,
    context: InferenceContext
  ) async throws {
    let result = SuiteResult(
      suite: name,
      elapsedSeconds: Date().timeIntervalSince(start),
      minimumAvailableBytes: await monitor.samples.minimumAvailableBytes,
      failure: error?.localizedDescription)
    log.debug("inference.saving_suite_report suite=\(name, privacy: .public)")
    let data = try JSONEncoder().encode(result)
    let path = context.evidence.appendingPathComponent("\(name)-result.json")
    try data.write(to: path, options: .atomic)
  }

  private static func runSuite(
    _ name: String, context: InferenceContext, broker: InferenceBroker
  ) async throws -> InferenceContext {
    log.debug("inference.suite_started suite=\(name, privacy: .public)")
    switch name {
    case "draft", "mtp", "experts":
      try await InferenceDraftSuites.run(name, context: context)
    case "architectures":
      try await InferenceArchitectureChecks.run(context: context)
    case "speech":
      try await InferenceSpeechChecks.run(context: context)
    case "embeddings":
      try await InferenceEmbeddingChecks.run(context: context)
    case "cluster":
      try InferenceClusterChecks(context: context, broker: broker).run()
    case "lifecycle":
      try await InferenceLifecycleChecks.run(context: context, broker: broker)
      try InferenceIntegration.lifecycle(context: context, broker: broker)
      try InferenceTerminalChecks.run(context: context, broker: broker)
      return try await InferenceReloadChecks.run(context: context, broker: broker)
    case "media":
      try await InferenceMediaChecks.run(context: context)
      try await InferenceVisionChecks(context: context).run()
    default:
      throw InferenceFailure("Unknown inference suite \(name).")
    }
    return context
  }
}
