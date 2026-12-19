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

  private static let intervalMilliseconds = 100
  private static let maximumSeconds = 7_200
  private static let millisecondsPerSecond = 1_000.0
  private static let attosecondsPerMillisecond = 1e15

  private let clock = ContinuousClock()
  private var previous: (time: ContinuousClock.Instant, available: Int64)?
  private(set) var samples = Samples()

  func watch(_ operation: @escaping @Sendable () async throws -> Void) async throws {
    samples = Samples()
    previous = nil
    try measure()
    let deadline = clock.now + .seconds(Self.maximumSeconds)
    try await withThrowingTaskGroup(of: Void.self) { group in
      group.addTask(operation: operation)
      group.addTask { try await self.sample(until: deadline) }
      defer { group.cancelAll() }
      try await group.next()
    }
    try measure()
  }

  private func sample(until deadline: ContinuousClock.Instant) async throws {
    for await _ in InferenceProcess.ticks(every: .milliseconds(Self.intervalMilliseconds)) {
      try Task.checkCancellation()
      try measure()
      guard clock.now < deadline else {
        throw InferenceFailure("Inference QA exceeded its two-hour deadline.")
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
