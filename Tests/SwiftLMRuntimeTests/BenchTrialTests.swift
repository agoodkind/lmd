//
//  BenchTrialTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import Synchronization
import XCTest

@testable import SwiftLMRuntime

private final class TrialBackend: MeasuredBenchBackend, Sendable {
  private let count = Mutex(0)
  private let models = Mutex<[String]>([])
  let beforeReply: @Sendable (String) async -> Void
  let reference: BrokerBenchBackend.ReferenceEngine?
  let shouldFail = Mutex(false)
  var calls: Int { count.withLock { $0 } }
  var loaded: [String] { models.withLock { $0 } }

  init(
    reference: BrokerBenchBackend.ReferenceEngine? = nil,
    beforeReply: @escaping @Sendable (String) async -> Void = { _ in
      // The default reply runs immediately.
    }
  ) {
    self.reference = reference
    self.beforeReply = beforeReply
  }

  func loadIfNeeded(_ model: BenchModelSpec) {
    models.withLock { $0.append(model.id) }
  }

  func unload(_: BenchModelSpec) {
    // The fake keeps only the model IDs.
  }

  func runChat(
    model _: BenchModelSpec,
    variant _: BenchVariant,
    systemPrompt _: String,
    userContent _: String,
    timeout _: TimeInterval
  ) throws -> Data {
    throw URLError(.unsupportedURL)
  }

  func runMeasuredChat(
    model _: BenchModelSpec,
    variant _: BenchVariant,
    systemPrompt: String,
    userContent _: String,
    timeout _: TimeInterval
  ) async throws -> BenchChatResult {
    let index = count.withLock { value in
      value += 1
      return value
    }
    await beforeReply(systemPrompt)
    if shouldFail.withLock({ $0 }) { throw URLError(.badServerResponse) }
    let metrics = BenchChatMetrics(
      elapsedSeconds: Double(index),
      firstTokenSeconds: 1,
      lastTokenSeconds: 1,
      promptTokens: 1,
      completionTokens: 1,
      cachedTokens: nil,
      engine: reference)
    return BenchChatResult(response: Data("{}".utf8), metrics: metrics)
  }
}

// MARK: - BenchTrialTests

final class BenchTrialTests: XCTestCase {
  private struct Pending: Sendable {
    let prompt: String
    let reply: CheckedContinuation<Void, Never>
  }

  private func config(
    contexts: [Int] = [128],
    parallelism: Int = 1,
    warmup: Int = 0,
    batches: Int = 1,
    seconds: Double? = nil
  ) throws -> BenchConfig {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    try Data("Write A.".utf8).write(to: root.appendingPathComponent("prompt.txt"))
    return BenchConfig(
      promptsDir: root.path,
      resultsDir: root.appendingPathComponent("results").path,
      models: contexts.map { BenchModelSpec(id: "tiny", contextSize: $0) },
      variants: [BenchVariant(name: "fixed", promptGlob: "*.txt")],
      parallelismPerModel: parallelism,
      runLabel: "dense",
      warmupBatches: warmup,
      measuredBatches: batches,
      sustainedSeconds: seconds)
  }

  func testRepeatedTrialsUseSimultaneousRequestsAndExcludeWarmup() async throws {
    let config = try config(parallelism: 2, warmup: 1, batches: 5)
    let requests = AsyncStream.makeStream(of: Pending.self)
    let backend = TrialBackend { prompt in
      await withCheckedContinuation { reply in
        if case .terminated = requests.continuation.yield(Pending(prompt: prompt, reply: reply)) {
          reply.resume()
        }
      }
    }
    let clock = Mutex(ContinuousClock.now)
    let now: @Sendable () -> ContinuousClock.Instant = { clock.withLock { $0 } }
    let runner = BenchOrchestrator(config: config, backend: backend, now: now)
    let report = Mutex<BenchTrialSummary?>(nil)
    let directory = Mutex<URL?>(nil)
    runner.trialFinished = { _, summary, folder in
      report.withLock { $0 = summary }
      directory.withLock { $0 = folder }
    }
    async let counts = runner.run()
    var iterator = requests.stream.makeAsyncIterator()
    for batch in 0..<6 {
      guard let first = await iterator.next(), let second = await iterator.next() else {
        fail("The trial stopped before both requests started.")
        return
      }
      expect(first.prompt) == "Write A."
      expect(second.prompt) == first.prompt
      let seconds = batch == 0 ? 99 : 2
      clock.withLock { $0 = $0.advanced(by: .seconds(seconds)) }
      first.reply.resume()
      second.reply.resume()
    }
    let completed = await counts
    expect(completed.completed) == 1
    let summary = try XCTUnwrap(report.withLock { $0 })
    expect(summary.runLabel) == "dense"
    expect(summary.elapsedSeconds) == 10
    expect(summary.completionTokens) == 10
    expect(summary.aggregateOutputTokensPerSecond) == 1
    expect(summary.latencySeconds.median) == 7.5
    expect(summary.latencySeconds.p95) == 12
    let folder = try XCTUnwrap(directory.withLock { $0 })
    let files = try FileManager.default.contentsOfDirectory(atPath: folder.path)
    expect(files.count) == 11
    expect(files.contains("summary.json")) == true
    requests.continuation.finish()
    let rerun = await runner.run()
    expect(rerun.completed) == 0
    expect(backend.loaded.count) == 1
  }

  private final class Observer: BenchTrialObserver {
    let resultFilename = "device.json"
    let boundaries = Mutex<[String]>([])

    func start(cell _: BenchCell, directory _: URL) {
      boundaries.withLock { $0.append("start") }
    }

    func stop(cell _: BenchCell, directory: URL) throws {
      boundaries.withLock { $0.append("stop") }
      try Data("{}".utf8).write(to: directory.appendingPathComponent(resultFilename))
    }
  }

  func testSustainedTrialsUseSeparateContextsAndRepeatMissingDeviceResults() async throws {
    let config = try config(contexts: [128, 256], seconds: 3)
    let clock = Mutex(ContinuousClock.now)
    let backend = TrialBackend(reference: .splash) { _ in
      clock.withLock { $0 = $0.advanced(by: .seconds(1)) }
    }
    let now: @Sendable () -> ContinuousClock.Instant = { clock.withLock { $0 } }
    let runner = BenchOrchestrator(config: config, backend: backend, now: now)
    let observer = Observer()
    runner.trialObserver = observer
    let directories = Mutex<[URL]>([])
    runner.trialFinished = { _, summary, folder in
      expect(summary.measuredBatches) == 3
      expect(summary.elapsedSeconds) == 3
      expect(summary.setupSeconds) == nil
      directories.withLock { $0.append(folder) }
    }
    let counts = await runner.run()
    expect(counts.completed) == 2
    expect(backend.loaded) == ["tiny", "tiny"]
    expect(backend.calls) == 6
    expect(observer.boundaries.withLock { $0 }) == ["start", "stop", "start", "stop"]
    let first = try XCTUnwrap(directories.withLock { $0.first })
    try FileManager.default.removeItem(at: first.appendingPathComponent(observer.resultFilename))
    let rerun = await runner.run()
    expect(rerun.completed) == 1
    expect(backend.calls) == 9
    expect(Set(directories.withLock { $0 }).count) == 3
  }

  func testObserverStopsWhenATimedBatchFails() async throws {
    let config = try config()
    let backend = TrialBackend()
    backend.shouldFail.withLock { $0 = true }
    let runner = BenchOrchestrator(config: config, backend: backend)
    let observer = Observer()
    runner.trialObserver = observer
    let counts = await runner.run()
    expect(counts.failed) == 1
    expect(observer.boundaries.withLock { $0 }) == ["start", "stop"]
    backend.shouldFail.withLock { $0 = false }
    let retry = await runner.run()
    expect(retry.completed) == 1
  }
}
