//
//  BenchTrial.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation

private let log = AppLogger.logger(category: "BenchTrial")

/// Observers sample a single cell from the end of warmup through the last measured batch.
public protocol BenchTrialObserver: Sendable {
  var resultFilename: String { get }

  func start(cell: BenchCell, directory: URL) async throws
  func stop(cell: BenchCell, directory: URL) async throws
}

// MARK: - BenchTrialSummary

public struct BenchTrialSummary: Encodable, Sendable, CustomStringConvertible {
  public let cell: BenchCell
  public let runLabel: String
  public let engine: BrokerBenchBackend.ReferenceEngine?
  public let warmupBatches: Int
  public let measuredBatches: Int
  public let parallelismPerModel: Int
  public let sustainedSeconds: Double?
  public let setupSeconds: Double?
  public let elapsedSeconds: Double
  public let completionTokens: Int?
  public let aggregateOutputTokensPerSecond: Double?
  public let latencySeconds: BenchChatMetrics.OutputGaps
  public let firstTokenSeconds: BenchChatMetrics.OutputGaps?
  public let batchSeconds: [Double]
  public let responseBytes: Int

  public var description: String {
    let rate = aggregateOutputTokensPerSecond.map { String(format: "%.2f", $0) } ?? "unavailable"
    return "requests=\(latencySeconds.count) measured_batches=\(measuredBatches) "
      + "median_s=\(latencySeconds.median) p95_s=\(latencySeconds.p95) "
      + "aggregate_output_tokens_per_second=\(rate)"
  }
}

// MARK: - BenchTrial

struct BenchTrial {
  let config: BenchConfig
  let cell: BenchCell
  let prompt: String
  let content: String
  let backend: any BenchBackend
  let fileManager: FileManager
  let now: @Sendable () -> ContinuousClock.Instant
  let observer: (any BenchTrialObserver)?

  private struct Identity: Encodable {
    let cell: BenchCell
    let runLabel: String
    let parallelism: Int
    let warmups: Int
    let batches: Int?
    let sustained: Double?
    let prompt: String
    let content: String
    let observerFile: String?
  }

  private struct Sample: Sendable {
    let index: Int
    let reply: BenchOrchestrator.Reply
    let latency: Double
    let finished: ContinuousClock.Instant
  }

  private struct Measurements {
    var latency: [Double] = []
    var firstToken: [Double] = []
    var batches: [Double] = []
    var elapsed = 0.0
    var active = 0.0
    var engine: BrokerBenchBackend.ReferenceEngine?
    var bytes = 0
    var tokens: Int?

    mutating func save(_ sample: Sample, in directory: URL) throws {
      let name = "batch-\(batches.count)-request-\(sample.index).json"
      try sample.reply.data.write(to: directory.appendingPathComponent(name), options: .atomic)
      log.debug("bench.response_saved file=\(name, privacy: .public)")
      bytes += sample.reply.data.count
      if let metrics = sample.reply.metrics {
        engine = metrics.engine
        latency.append(metrics.elapsedSeconds)
        if let first = metrics.firstTokenSeconds { firstToken.append(first) }
        tokens = (tokens ?? 0) + metrics.completionTokens
      } else {
        latency.append(sample.latency)
      }
    }
  }

  /// Only a complete set of measured responses and a final summary can satisfy a restart.
  func prepareDirectory() throws -> URL? {
    let identity = Identity(
      cell: cell,
      runLabel: config.runLabel,
      parallelism: config.parallelismPerModel,
      warmups: config.warmupBatches,
      batches: config.measuredBatches,
      sustained: config.sustainedSeconds,
      prompt: prompt,
      content: content,
      observerFile: observer?.resultFilename)
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    let digest = SHA256.hash(data: try encoder.encode(identity))
    let key = digest.map { String(format: "%02x", $0) }.joined()
    let root = URL(fileURLWithPath: config.resultsDir).appendingPathComponent("trials")
      .appendingPathComponent(key)
    if config.skipExisting, fileManager.fileExists(atPath: root.path) {
      let runs = try fileManager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
      if try runs.contains(where: complete) { return nil }
    }
    let directory = root.appendingPathComponent(UUID().uuidString)
    try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
    return directory
  }

  private func complete(_ directory: URL) throws -> Bool {
    struct Saved: Decodable {
      let measuredBatches: Int
      let batchSeconds: [Double]
      let elapsedSeconds: Double
    }
    let file = directory.appendingPathComponent("summary.json")
    guard fileManager.fileExists(atPath: file.path) else { return false }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let saved: Saved
    do {
      saved = try decoder.decode(Saved.self, from: Data(contentsOf: file))
    } catch is DecodingError {
      log.error("bench.invalid_trial_summary file=\(file.path, privacy: .public)")
      return false
    }
    let minimum = config.sustainedSeconds ?? 0
    guard saved.measuredBatches >= (config.measuredBatches ?? 1),
      saved.batchSeconds.count == saved.measuredBatches, saved.elapsedSeconds >= minimum,
      saved.batchSeconds.reduce(0, +) >= minimum
    else { return false }
    if let observer {
      let artifact = directory.appendingPathComponent(observer.resultFilename)
      guard fileManager.fileExists(atPath: artifact.path) else { return false }
    }
    for batch in 1...saved.measuredBatches {
      for index in 1...config.parallelismPerModel {
        let result = directory.appendingPathComponent("batch-\(batch)-request-\(index).json")
        guard fileManager.fileExists(atPath: result.path) else { return false }
      }
    }
    return true
  }

  func run(in directory: URL, setupSeconds: Double?) async throws -> BenchTrialSummary {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("BenchTrial", id: signposter.makeSignpostID())
    defer { signposter.endInterval("BenchTrial", interval) }
    for _ in 0..<config.warmupBatches {
      _ = try await batch()
    }
    try Task.checkCancellation()
    try await observer?.start(cell: cell, directory: directory)
    let measured: Measurements
    do {
      measured = try await measure(in: directory)
    } catch {
      do {
        try await observer?.stop(cell: cell, directory: directory)
      } catch {
        log.error("bench.observer_stop_failed error=\(error, privacy: .private)")
      }
      throw error
    }
    try await observer?.stop(cell: cell, directory: directory)
    try Task.checkCancellation()
    let summary = try report(measured, setupSeconds: setupSeconds)
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let destination = directory.appendingPathComponent("summary.json")
    try encoder.encode(summary).write(to: destination, options: .atomic)
    log.notice("bench.trial_finished batches=\(summary.measuredBatches, privacy: .public)")
    return summary
  }

  private func batch() async throws -> [Sample] {
    try Task.checkCancellation()
    let timeout = config.testTimeoutSeconds
    return try await withThrowingTaskGroup(of: Sample.self) { group in
      for index in 1...config.parallelismPerModel {
        group.addTask { [now, backend, cell, prompt, content] in
          let start = now()
          let reply = try await BenchOrchestrator.Reply(
            backend: backend,
            cell: cell,
            prompt: prompt,
            content: content,
            timeout: timeout)
          let finish = now()
          let latency = start.duration(to: finish) / .seconds(1)
          return Sample(index: index, reply: reply, latency: latency, finished: finish)
        }
      }
      var samples: [Sample] = []
      for try await sample in group { samples.append(sample) }
      return samples
    }
  }

  private func measure(in directory: URL) async throws -> Measurements {
    var measured = Measurements()
    let start = now()
    var dispatch = start
    repeat {
      let samples = try await batch()
      guard let finish = samples.map(\.finished).max() else {
        throw BenchControlError("parallelism_per_model")
      }
      let duration = dispatch.duration(to: finish) / .seconds(1)
      measured.batches.append(duration)
      measured.active += duration
      measured.elapsed = start.duration(to: finish) / .seconds(1)
      for sample in samples { try measured.save(sample, in: directory) }
      dispatch = now()
    } while measured.batches.count < (config.measuredBatches ?? 1)
      || measured.active < (config.sustainedSeconds ?? 0)
    return measured
  }

  private func report(_ measured: Measurements, setupSeconds: Double?) throws -> BenchTrialSummary {
    guard let latency = BenchChatMetrics.OutputGaps(measured.latency) else {
      throw BenchControlError("measured_batches")
    }
    let throughput: Double? =
      measured.elapsed > 0 ? measured.tokens.map { Double($0) / measured.elapsed } : nil
    return BenchTrialSummary(
      cell: cell,
      runLabel: config.runLabel,
      engine: measured.engine,
      warmupBatches: config.warmupBatches,
      measuredBatches: measured.batches.count,
      parallelismPerModel: config.parallelismPerModel,
      sustainedSeconds: config.sustainedSeconds,
      setupSeconds: measured.engine == nil ? setupSeconds : nil,
      elapsedSeconds: measured.elapsed,
      completionTokens: measured.tokens,
      aggregateOutputTokensPerSecond: throughput,
      latencySeconds: latency,
      firstTokenSeconds: BenchChatMetrics.OutputGaps(measured.firstToken),
      batchSeconds: measured.batches,
      responseBytes: measured.bytes)
  }
}
