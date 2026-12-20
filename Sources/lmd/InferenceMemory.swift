//
//  InferenceMemory.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceMemory")

actor InferenceMemory {
  struct Samples: Codable {
    var initialAvailableBytes: Int64?
    var minimumAvailableBytes: Int64?
    var sampleCount = 0
    var maximumIntervalMilliseconds: Double = 0
    var largestSampleDropBytes: Int64 = 0
    var peakDropBytes: Int64 = 0
    var pressureFlags: UInt32 = 0
  }

  static let defaultMaximumSeconds = 7_200
  private static let intervalMilliseconds = 100
  private static let millisecondsPerSecond = 1_000.0
  private static let attosecondsPerMillisecond = 1e15

  private let clock = ContinuousClock()
  private let maximumSeconds: Int
  private var previous: (time: ContinuousClock.Instant, available: Int64)?
  private(set) var samples = Samples()

  init(maximumSeconds: Int) {
    self.maximumSeconds = maximumSeconds
  }

  func watch<Result: Sendable>(
    _ operation: @escaping @Sendable () async throws -> Result
  ) async throws -> Result {
    samples = Samples()
    previous = nil
    try measure()
    let deadline = clock.now + .seconds(maximumSeconds)
    let result = try await withThrowingTaskGroup(of: Result.self) { group in
      group.addTask(operation: operation)
      group.addTask {
        try await self.sample(until: deadline)
        throw CancellationError()
      }
      defer { group.cancelAll() }
      do {
        guard let result = try await group.next() else { throw CancellationError() }
        return result
      } catch {
        let failure = error
        group.cancelAll()
        while !group.isEmpty {
          do { _ = try await group.next() } catch {
            log.debug(
              "inference.cancelled_task_finished error=\(error.localizedDescription, privacy: .public)"
            )
            if let cleanup = error as? InferenceWorkspaceCleanupFailure {
              throw InferenceWorkspaceCleanupFailure(cleanup.localizedDescription, primary: failure)
            }
          }
        }
        throw failure
      }
    }
    try Task.checkCancellation()
    try measure()
    return result
  }

  private func sample(until deadline: ContinuousClock.Instant) async throws {
    for await _ in InferenceProcess.ticks(every: .milliseconds(Self.intervalMilliseconds)) {
      try Task.checkCancellation()
      try measure()
      guard clock.now < deadline else {
        throw InferenceRunInterruption(
          "Inference QA exceeded its memory watch limit of \(maximumSeconds) seconds.")
      }
    }
  }

  private func measure() throws {
    let available = try InferenceProcess.availableMemory()
    let now = clock.now
    let initial = samples.initialAvailableBytes ?? available
    samples.initialAvailableBytes = initial
    samples.minimumAvailableBytes = min(samples.minimumAvailableBytes ?? available, available)
    samples.peakDropBytes = max(samples.peakDropBytes, initial - available)
    samples.sampleCount += 1
    if let previous {
      let elapsed = previous.time.duration(to: now).components
      let milliseconds =
        Double(elapsed.seconds) * Self.millisecondsPerSecond
        + Double(elapsed.attoseconds) / Self.attosecondsPerMillisecond
      samples.maximumIntervalMilliseconds = max(samples.maximumIntervalMilliseconds, milliseconds)
      samples.largestSampleDropBytes = max(
        samples.largestSampleDropBytes, previous.available - available)
    }
    previous = (now, available)
    let pressure = try InferenceProcess.memoryPressure()
    samples.pressureFlags |= pressure
    log.debug("inference.memory_sample available_bytes=\(available, privacy: .public)")
    try InferenceProcess.checkMemory(available, pressure: pressure)
  }
}
