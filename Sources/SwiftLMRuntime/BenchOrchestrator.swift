//
//  BenchOrchestrator.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "BenchOrchestrator")

// MARK: - Backend abstraction

/// Minimal surface the orchestrator needs from whatever spawns and talks
/// to a model server.
public protocol BenchBackend: AnyObject, Sendable {
  /// Load the given model at the given context size. Blocks until ready
  /// or throws. Implementations cache the active model so repeated calls
  /// with the same (id, ctx) become no-ops.
  func loadIfNeeded(_ model: BenchModelSpec) throws

  /// Return the response bytes that the orchestrator writes to disk.
  func runChat(
    model: BenchModelSpec,
    variant: BenchVariant,
    systemPrompt: String,
    userContent: String,
    timeout: TimeInterval
  ) async throws -> Data

  /// Shut down any running server associated with the given model.
  func unload(_ model: BenchModelSpec)
}

// MARK: - MeasuredBenchBackend

public protocol MeasuredBenchBackend: BenchBackend {
  func runMeasuredChat(
    model: BenchModelSpec,
    variant: BenchVariant,
    systemPrompt: String,
    userContent: String,
    timeout: TimeInterval
  ) async throws -> BenchChatResult
}

// MARK: - BenchModelMetrics

public struct BenchModelMetrics: Sendable, CustomStringConvertible {
  public internal(set) var completed = 0
  public internal(set) var failed = 0
  public internal(set) var completionTokens: Int?
  public internal(set) var elapsedSeconds: TimeInterval?

  /// Count successful completions over wall time from the first dispatch to the last response.
  public var outputTokensPerSecond: Double? {
    guard let completionTokens, let elapsedSeconds, elapsedSeconds > 0 else { return nil }
    return Double(completionTokens) / elapsedSeconds
  }

  public var description: String {
    let elapsed = elapsedSeconds.map { String(format: "%.3fs", $0) } ?? "unavailable"
    let tokens = completionTokens.map(String.init) ?? "unavailable"
    let rate = outputTokensPerSecond.map { String(format: "%.2f", $0) } ?? "unavailable"
    return "completed=\(completed) failed=\(failed) elapsed=\(elapsed) "
      + "completion_tokens=\(tokens) aggregate_output_tokens_per_second=\(rate)"
  }
}

// MARK: - Progress events

/// Lifecycle events the orchestrator emits so UIs can render progress.
public enum BenchEvent: Sendable {
  case cellFailed(cell: BenchCell, error: String)
  case cellFinished(cell: BenchCell, elapsed: TimeInterval, bytes: Int)
  case cellStarted(cell: BenchCell)
  case modelFinished(model: BenchModelSpec)
  case modelStarting(model: BenchModelSpec, pending: Int)
  case runFinished(completed: Int, failed: Int)
  case runStarted(totalCells: Int)
}

/// Single-method delegate. Kept as a closure so tests and GUIs can just
/// pass a throwaway lambda instead of conforming to a protocol.
public typealias BenchEventHandler = @Sendable (BenchEvent) -> Void

// MARK: - BenchMeasurement

public enum BenchMeasurement: Sendable {
  case cellFinished(cell: BenchCell, metrics: BenchChatMetrics, bytes: Int)
  case modelFinished(model: BenchModelSpec, metrics: BenchModelMetrics)
}

// MARK: - Orchestrator

/// Runs a `BenchConfig` to completion using an injected `BenchBackend`.
///
/// The orchestrator owns the retry / skip / filesystem policy. It does
/// NOT own process management (`BenchBackend` does) or thermal policy
/// (`FanCoordinator` does). Those live in their own layers.
public final class BenchOrchestrator {
  struct Reply: Sendable {
    let data: Data
    let metrics: BenchChatMetrics?

    init(
      backend: BenchBackend,
      cell: BenchCell,
      prompt: String,
      content: String,
      timeout: TimeInterval
    ) async throws {
      if let measured = backend as? MeasuredBenchBackend {
        let reply = try await measured.runMeasuredChat(
          model: cell.model,
          variant: cell.variant,
          systemPrompt: prompt,
          userContent: content,
          timeout: timeout)
        data = reply.response
        metrics = reply.metrics
      } else {
        data = try await backend.runChat(
          model: cell.model,
          variant: cell.variant,
          systemPrompt: prompt,
          userContent: content,
          timeout: timeout)
        metrics = nil
      }
    }
  }

  private struct Response: Sendable {
    let cell: BenchCell
    let result: Result<Reply, Error>
    let started: ContinuousClock.Instant
    let finished: ContinuousClock.Instant
  }

  public let config: BenchConfig
  public let backend: BenchBackend
  public let events: BenchEventHandler
  public var measurements: (@Sendable (BenchMeasurement) -> Void)?
  public var trialObserver: (any BenchTrialObserver)?
  public var trialFinished: (@Sendable (BenchCell, BenchTrialSummary, URL) -> Void)?
  private let fileManager: FileManager
  private let promptsDir: String
  private let now: @Sendable () -> ContinuousClock.Instant

  @preconcurrency
  public init(
    config: BenchConfig,
    backend: BenchBackend,
    fileManager: FileManager = .default,
    now: @escaping @Sendable () -> ContinuousClock.Instant = { .now },
    events: @escaping BenchEventHandler = { _ in
      // Callers can omit progress reporting.
    }
  ) {
    self.config = config
    self.backend = backend
    self.fileManager = fileManager
    self.events = events
    self.promptsDir = config.promptsDir
    self.now = now
  }

  // MARK: - Run

  /// Walk the matrix and execute every pending cell in order. Returns
  /// (completed, failed) counts.
  @discardableResult
  public func run() async -> (completed: Int, failed: Int) {
    var matrix = config.expandMatrix(fileManager: fileManager)
    if config.skipExisting, !config.repeatedTrialsEnabled {
      matrix = matrix.filter { cell in
        !fileManager.fileExists(atPath: cell.resultPath(under: config.resultsDir))
      }
    }

    events(.runStarted(totalCells: matrix.count))

    // Group by model so we reload the backend once per model rather than
    // once per cell. Stable by first-seen order.
    let cellsByModel = groupByModel(matrix)
    var completed = 0
    var failed = 0

    for (model, cells) in cellsByModel {
      if Task.isCancelled { break }
      events(.modelStarting(model: model, pending: cells.count))
      let metrics = await runModel(model, cells: cells)
      completed += metrics.completed
      failed += metrics.failed
      measurements?(.modelFinished(model: model, metrics: metrics))
      events(.modelFinished(model: model))
    }
    events(.runFinished(completed: completed, failed: failed))
    return (completed, failed)
  }

  // MARK: - Helpers

  private func runModel(_ model: BenchModelSpec, cells: [BenchCell]) async -> BenchModelMetrics {
    var metrics = BenchModelMetrics()
    do {
      _ = try config.validated()
      if config.repeatedTrialsEnabled { return await runTrials(cells) }
      try backend.loadIfNeeded(model)
    } catch {
      for cell in cells {
        events(.cellFailed(cell: cell, error: "load failed: \(error)"))
      }
      metrics.failed = cells.count
      return metrics
    }

    let timeout = config.testTimeoutSeconds
    var start: ContinuousClock.Instant?
    var finish: ContinuousClock.Instant?
    await withTaskGroup(of: Response.self) { group in
      var pending = cells.makeIterator()
      var active = 0
      while true {
        while active < config.parallelismPerModel, let cell = pending.next() {
          guard let prompt = readPrompt(cell.promptFilename) else {
            metrics.failed += 1
            events(.cellFailed(cell: cell, error: "missing prompt file"))
            continue
          }
          let content = truncateUTF8(
            loadUserContent(cell: cell), maxBytes: cell.variant.maxInputBytes)
          events(.cellStarted(cell: cell))
          let started = now()
          if start == nil { start = started }
          group.addTask { [backend, now] in
            let result: Result<Reply, Error>
            do {
              let reply = try await Reply(
                backend: backend, cell: cell, prompt: prompt, content: content, timeout: timeout)
              result = .success(reply)
            } catch {
              log.debug("bench.request_failed model=\(model.id, privacy: .public)")
              result = .failure(error)
            }
            return Response(cell: cell, result: result, started: started, finished: now())
          }
          active += 1
        }
        guard let response = await group.next() else { break }
        active -= 1
        finish = max(finish ?? response.finished, response.finished)
        record(response, metrics: &metrics)
      }
    }
    if let start, let finish {
      metrics.elapsedSeconds = start.duration(to: finish) / .seconds(1)
    }
    return metrics
  }

  private func runTrials(_ cells: [BenchCell]) async -> BenchModelMetrics {
    var metrics = BenchModelMetrics()
    var loaded = false
    for cell in cells {
      do {
        try Task.checkCancellation()
        let prompt = try String(
          contentsOf: URL(fileURLWithPath: promptsDir).appendingPathComponent(cell.promptFilename),
          encoding: .utf8)
        let trial = BenchTrial(
          config: config,
          cell: cell,
          prompt: prompt,
          content: loadUserContent(cell: cell),
          backend: backend,
          fileManager: fileManager,
          now: now,
          observer: trialObserver)
        guard let directory = try trial.prepareDirectory() else { continue }
        var setupSeconds: Double?
        if !loaded {
          let start = now()
          try backend.loadIfNeeded(cell.model)
          loaded = true
          let duration = start.duration(to: now()) / .seconds(1)
          if duration > 0 { setupSeconds = duration }
        }
        events(.cellStarted(cell: cell))
        let summary = try await trial.run(in: directory, setupSeconds: setupSeconds)
        metrics.completed += 1
        if let tokens = summary.completionTokens {
          metrics.completionTokens = (metrics.completionTokens ?? 0) + tokens
        }
        metrics.elapsedSeconds = (metrics.elapsedSeconds ?? 0) + summary.elapsedSeconds
        trialFinished?(cell, summary, directory)
        events(
          .cellFinished(cell: cell, elapsed: summary.elapsedSeconds, bytes: summary.responseBytes))
      } catch {
        metrics.failed += 1
        log.error("bench.trial_failed error=\(error, privacy: .private)")
        events(.cellFailed(cell: cell, error: String(describing: error)))
        if Task.isCancelled { break }
      }
    }
    return metrics
  }

  private func record(_ response: Response, metrics: inout BenchModelMetrics) {
    let cell = response.cell
    do {
      let result = try response.result.get()
      try writeResult(bytes: result.data, cell: cell)
      let elapsed = response.started.duration(to: now()) / .seconds(1)
      metrics.completed += 1
      if let measured = result.metrics {
        metrics.completionTokens = (metrics.completionTokens ?? 0) + measured.completionTokens
        measurements?(.cellFinished(cell: cell, metrics: measured, bytes: result.data.count))
      }
      events(.cellFinished(cell: cell, elapsed: elapsed, bytes: result.data.count))
    } catch {
      metrics.failed += 1
      log.error(
        "bench.cell_failed model=\(cell.model.id, privacy: .public) error=\(error, privacy: .private)"
      )
      events(.cellFailed(cell: cell, error: "\(error)"))
    }
  }

  /// Preserve the order in which models first appear while grouping cells.
  func groupByModel(_ cells: [BenchCell]) -> [(BenchModelSpec, [BenchCell])] {
    var seen: [BenchModelSpec: Int] = [:]
    var buckets: [(BenchModelSpec, [BenchCell])] = []
    for cell in cells {
      if let idx = seen[cell.model] {
        buckets[idx].1.append(cell)
      } else {
        seen[cell.model] = buckets.count
        buckets.append((cell.model, [cell]))
      }
    }
    return buckets
  }

  private func readPrompt(_ filename: String) -> String? {
    let path = "\(promptsDir)/\(filename)"
    return try? String(contentsOfFile: path, encoding: .utf8)
  }

  private func loadUserContent(cell: BenchCell) -> String {
    // If a repo path is configured, dump the repo contents; otherwise the
    // prompt file is the entire exchange and there's no user content.
    if let repo = config.repoPath {
      let limit = cell.model.maxInputBytesOverride ?? cell.variant.maxInputBytes
      return truncateUTF8(readRepoDump(repo: repo, maxBytes: limit), maxBytes: limit)
    }
    return ""
  }

  private func readRepoDump(repo: String, maxBytes: Int) -> String {
    // Minimal version: concatenate every UTF-8 file under `repo` until we
    // hit the byte budget. The real swiftbench does this with priority
    // extensions; we mirror the general shape here.
    var out = ""
    guard let enumerator = fileManager.enumerator(atPath: repo) else { return "" }
    for case let rel as String in enumerator {
      let full = "\(repo)/\(rel)"
      var isDir: ObjCBool = false
      guard fileManager.fileExists(atPath: full, isDirectory: &isDir), !isDir.boolValue else {
        continue
      }
      if rel.contains(".git/") || rel.contains("node_modules/") { continue }
      guard let content = try? String(contentsOfFile: full, encoding: .utf8) else { continue }
      let header = "=== \(rel) ===\n"
      if out.utf8.count + header.utf8.count + content.utf8.count >= maxBytes {
        let remaining = maxBytes - out.utf8.count - header.utf8.count
        let minimumRemaining = 64
        if remaining > minimumRemaining {
          out += header + String(content.prefix(remaining))
        }
        break
      }
      out += header + content + "\n"
    }
    return out
  }

  private func truncateUTF8(_ text: String, maxBytes: Int) -> String {
    if text.utf8.count <= maxBytes { return text }
    return String(text.prefix(maxBytes))
  }

  private func writeResult(bytes: Data, cell: BenchCell) throws {
    let path = cell.resultPath(under: config.resultsDir)
    let dir = (path as NSString).deletingLastPathComponent
    try? fileManager.createDirectory(atPath: dir, withIntermediateDirectories: true)
    try bytes.write(to: URL(fileURLWithPath: path))
  }
}
