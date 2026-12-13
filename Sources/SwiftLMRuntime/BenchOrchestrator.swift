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

  /// Run one chat request and return the completion JSON and client measurements.
  func runChat(
    model: BenchModelSpec,
    variant: BenchVariant,
    systemPrompt: String,
    userContent: String,
    timeout: TimeInterval
  ) async throws -> BenchChatResult

  /// Shut down any running server associated with the given model.
  func unload(_ model: BenchModelSpec)
}

// MARK: - BenchModelMetrics

public struct BenchModelMetrics: Sendable, CustomStringConvertible {
  public internal(set) var completed = 0
  public internal(set) var failed = 0
  public internal(set) var completionTokens = 0
  public internal(set) var elapsedSeconds: TimeInterval = 0

  /// Count successful completions over wall time from the first dispatch to the last response.
  public var outputTokensPerSecond: Double? {
    guard completed > 0, elapsedSeconds > 0 else { return nil }
    return Double(completionTokens) / elapsedSeconds
  }

  public var description: String {
    let elapsed = String(format: "%.3fs", elapsedSeconds)
    let rate = outputTokensPerSecond.map { String(format: "%.2f", $0) } ?? "unavailable"
    return "completed=\(completed) failed=\(failed) elapsed=\(elapsed) "
      + "completion_tokens=\(completionTokens) aggregate_output_tokens_per_second=\(rate)"
  }
}

// MARK: - Progress events

/// Lifecycle events the orchestrator emits so UIs can render progress.
public enum BenchEvent: Sendable {
  case cellFailed(cell: BenchCell, error: String)
  case cellFinished(cell: BenchCell, metrics: BenchChatMetrics, bytes: Int)
  case cellStarted(cell: BenchCell)
  case modelFinished(model: BenchModelSpec, metrics: BenchModelMetrics)
  case modelStarting(model: BenchModelSpec, pending: Int)
  case runFinished(completed: Int, failed: Int)
  case runStarted(totalCells: Int)
}

/// Single-method delegate. Kept as a closure so tests and GUIs can just
/// pass a throwaway lambda instead of conforming to a protocol.
public typealias BenchEventHandler = @Sendable (BenchEvent) -> Void

// MARK: - Orchestrator

/// Runs a `BenchConfig` to completion using an injected `BenchBackend`.
///
/// The orchestrator owns the retry / skip / filesystem policy. It does
/// NOT own process management (`BenchBackend` does) or thermal policy
/// (`FanCoordinator` does). Those live in their own layers.
public final class BenchOrchestrator {
  private struct Response: Sendable {
    let cell: BenchCell
    let result: Result<BenchChatResult, Error>
    let finished: ContinuousClock.Instant
  }

  public let config: BenchConfig
  public let backend: BenchBackend
  public let events: BenchEventHandler
  private let fileManager: FileManager
  private let promptsDir: String
  private let now: @Sendable () -> ContinuousClock.Instant

  @preconcurrency
  public init(
    config: BenchConfig,
    backend: BenchBackend,
    fileManager: FileManager = .default,
    now: @escaping @Sendable () -> ContinuousClock.Instant = { .now },
    events: @escaping BenchEventHandler = { _ in }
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
    if config.skipExisting {
      matrix = matrix.filter {
        !fileManager.fileExists(atPath: $0.resultPath(under: config.resultsDir))
      }
    }

    events(.runStarted(totalCells: matrix.count))

    // Group by model so we reload the backend once per model rather than
    // once per cell. Stable by first-seen order.
    let cellsByModel = groupByModel(matrix)
    var completed = 0
    var failed = 0

    for (model, cells) in cellsByModel {
      events(.modelStarting(model: model, pending: cells.count))
      let metrics = await runModel(model, cells: cells)
      completed += metrics.completed
      failed += metrics.failed
      events(.modelFinished(model: model, metrics: metrics))
    }
    events(.runFinished(completed: completed, failed: failed))
    return (completed, failed)
  }

  // MARK: - Helpers

  private func runModel(_ model: BenchModelSpec, cells: [BenchCell]) async -> BenchModelMetrics {
    var metrics = BenchModelMetrics()
    do {
      guard config.parallelismPerModel > 0 else {
        throw BenchError.invalidParallelism
      }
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
          if start == nil { start = now() }
          group.addTask { [backend, now] in
            let result: Result<BenchChatResult, Error>
            do {
              let reply = try await backend.runChat(
                model: model,
                variant: cell.variant,
                systemPrompt: prompt,
                userContent: content,
                timeout: timeout)
              result = .success(reply)
            } catch {
              log.debug("bench.request_failed model=\(model.id, privacy: .public)")
              result = .failure(error)
            }
            return Response(cell: cell, result: result, finished: now())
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

  private enum BenchError: Error, CustomStringConvertible {
    case invalidParallelism

    var description: String { "parallelism_per_model must be positive." }
  }

  private func record(_ response: Response, metrics: inout BenchModelMetrics) {
    let cell = response.cell
    do {
      let result = try response.result.get()
      try writeResult(bytes: result.response, cell: cell)
      metrics.completed += 1
      metrics.completionTokens += result.metrics.completionTokens
      events(.cellFinished(cell: cell, metrics: result.metrics, bytes: result.response.count))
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
    var seen: [String: Int] = [:]
    var buckets: [(BenchModelSpec, [BenchCell])] = []
    for cell in cells {
      if let idx = seen[cell.model.id] {
        buckets[idx].1.append(cell)
      } else {
        seen[cell.model.id] = buckets.count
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
      return readRepoDump(repo: repo, maxBytes: cell.variant.maxInputBytes)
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
        if remaining > 64 {
          out += header + String(content.prefix(remaining))
        }
        break
      }
      out += header + content + "\n"
    }
    return out
  }

  private func truncateUTF8(_ s: String, maxBytes: Int) -> String {
    if s.utf8.count <= maxBytes { return s }
    return String(s.prefix(maxBytes))
  }

  private func writeResult(bytes: Data, cell: BenchCell) throws {
    let path = cell.resultPath(under: config.resultsDir)
    let dir = (path as NSString).deletingLastPathComponent
    try? fileManager.createDirectory(atPath: dir, withIntermediateDirectories: true)
    try bytes.write(to: URL(fileURLWithPath: path))
  }
}
