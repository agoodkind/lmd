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
        let failure = error
        do { try await Self.saveRunResult(monitor, error: failure, evidence: evidence) } catch {
          log.error(
            "inference.run_report_failed error=\(error.localizedDescription, privacy: .public)")
        }
        throw failure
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
    try FileManager.default.createDirectory(
      at: work, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    do {
      try Data((work.path + "\n").utf8).write(
        to: evidence.appending(component: "workspace.txt"), options: .atomic)
      let products = repository.appending(path: "Products/Build/\(configuration)")
      try InferenceEvidence.capture(root: repository, products: products, evidence: evidence)
      let (fixtures, exporters) = try await InferenceFixtures.generate(
        root: repository, work: work, configuration: configuration, suites: Set(selection))
      var checks = exporters
      try await checks.attempt("fixture-evidence") {
        try InferenceEvidence.captureFixtures(fixtures, evidence: evidence)
      }
      try await checks.attempt("suites") {
        try await verifySuites(
          selection,
          root: repository,
          fixtures: fixtures,
          evidence: evidence,
          configuration: configuration)
      }
      try checks.finish(at: evidence.appending(component: "checks.json"))
    } catch let interruption as InferenceWorkspaceCleanupFailure {
      throw InferenceWorkspaceCleanupFailure(
        "The workspace remains at \(work.path).", primary: interruption)
    } catch {
      let failure = error
      do { try finalizeWork(work, evidence: evidence) } catch {
        throw InferenceFailure(
          "\(failure.localizedDescription) Cleanup failed. \(error.localizedDescription)")
      }
      throw failure
    }
    try finalizeWork(work, evidence: evidence)
  }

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
    _ selection: [String], root: URL, fixtures: URL, evidence: URL, configuration: String
  ) async throws {
    let monitor = InferenceMemory()
    var failures: [String] = []
    for name in selection {
      try Task.checkCancellation()
      let start = Date()
      do {
        try await monitor.watch {
          let directory = evidence.appending(component: name)
          try runSuiteDirectory(directory)
          try await runSuite(
            name, root: root, fixtures: fixtures, evidence: directory, configuration: configuration)
        }
      } catch {
        failures.append("\(name). \(error.localizedDescription)")
        let interruption = error
        do {
          try await saveResult(
            name, from: start, monitor: monitor, error: interruption, evidence: evidence)
        } catch {
          log.error(
            "inference.suite_report_failed suite=\(name, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
          )
          failures.append("\(name) report. \(error.localizedDescription)")
        }
        if interruption is InferenceWorkspaceCleanupFailure
          || interruption is InferenceRunInterruption
          || interruption is CancellationError || Task.isCancelled
        {
          throw interruption
        }
        continue
      }
      do {
        try await saveResult(name, from: start, monitor: monitor, error: nil, evidence: evidence)
        log.notice("inference.suite_passed suite=\(name, privacy: .public)")
      } catch {
        log.error(
          "inference.suite_report_failed suite=\(name, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
        )
        failures.append("\(name) report. \(error.localizedDescription)")
      }
    }
    guard failures.isEmpty else { throw InferenceFailure(failures.joined(separator: "\n")) }
  }

  private static func runSuiteDirectory(_ directory: URL) throws {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
  }

  private static func saveResult(
    _ name: String,
    from start: Date,
    monitor: InferenceMemory,
    error: Error?,
    evidence: URL
  ) async throws {
    let result = SuiteResult(
      suite: name,
      elapsedSeconds: Date().timeIntervalSince(start),
      minimumAvailableBytes: await monitor.samples.minimumAvailableBytes,
      failure: error?.localizedDescription)
    log.debug("inference.saving_suite_report suite=\(name, privacy: .public)")
    let data = try JSONEncoder().encode(result)
    let path = evidence.appendingPathComponent("\(name)-result.json")
    try data.write(to: path, options: .atomic)
  }

  private static func runSuite(
    _ name: String, root: URL, fixtures: URL, evidence: URL, configuration: String
  ) async throws {
    let probes = ["long-video", "coreml", "smoke", "dense", "integration", "terminal", "reload"]
    let cases = name == "lifecycle" ? probes : [name]
    var checks = InferenceChecks()
    let report = evidence.appending(component: "checks.json")
    do {
      for probe in cases {
        try await checks.attempt(probe) {
          let work = fixtures.deletingLastPathComponent().appending(component: probe)
          let broker = try InferenceBroker(root: root, work: work, configuration: configuration)
          try await verifyInBroker(
            broker, fixtures: fixtures, evidence: evidence.appending(component: probe), suite: name
          ) { context in
            try await runProbe(probe, context: context, broker: broker)
          }
        }
      }
    } catch {
      let failure = error
      do { try checks.save(to: report) } catch {
        log.error(
          "inference.probe_report_failed error=\(error.localizedDescription, privacy: .public)")
      }
      throw failure
    }
    try checks.finish(at: report)
  }

  private static func runProbe(
    _ name: String, context: InferenceContext, broker: InferenceBroker
  ) async throws {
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
    case "long-video": try await InferenceLifecycleChecks.longVideo(context)
    case "coreml": try await InferenceLifecycleChecksCoreML(context: context, broker: broker).run()
    case "smoke": try await InferenceLifecycleChecks.runSmoke(context: context, broker: broker)
    case "dense", "integration":
      try InferenceIntegration.lifecycle(context: context, broker: broker, dense: name == "dense")
    case "terminal": try await InferenceTerminalChecks.run(context: context, broker: broker)
    case "reload": _ = try await InferenceReloadChecks.run(context: context, broker: broker)
    case "media":
      try await InferenceMediaChecks.run(context: context)
    default:
      throw InferenceFailure("Unknown inference suite \(name).")
    }
  }
}
