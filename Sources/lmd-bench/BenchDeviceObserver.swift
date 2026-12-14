//
//  BenchDeviceObserver.swift
//  LMDBenchTool
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMRuntime

private let log = AppLogger.logger(category: "BenchDeviceObserver")
private let signposter = AppLogger.signposter(category: "Performance")

// MARK: - BenchDeviceObserver

/// Collect host measurements around the timed batches of one benchmark trial.
public actor BenchDeviceObserver: BenchTrialObserver {
  nonisolated public let resultFilename = "device.json"

  private struct Trial {
    let cell: BenchCell
    let start: ContinuousClock.Instant
    let worker: Task<DeviceCapture, Never>
  }

  private let source: DeviceSampleSource
  private var current: Trial?

  public init() {
    self.init(source: .macmon)
  }

  init(source: DeviceSampleSource) {
    self.source = source
  }

  public func start(cell: BenchCell, directory: URL) async throws {
    guard current == nil else { throw DeviceSampleError("Stop the previous device trial first.") }
    let initial: DeviceFrame
    do {
      initial = try await source.read()
    } catch {
      let failure = DeviceSampleError(error)
      let report = DeviceReport(cell: cell, duration: 0, capture: .init(failure: failure.message))
      try report.write(to: directory.appendingPathComponent(resultFilename))
      throw failure
    }
    let origin = source.now()
    let worker = Task(priority: .utility) { [source] in
      await source.collect(initial: initial, origin: origin)
    }
    current = Trial(cell: cell, start: origin, worker: worker)
    log.info("device.sampling_started model=\(cell.model.id, privacy: .public)")
  }

  public func stop(cell: BenchCell, directory: URL) async throws {
    guard let trial = current, trial.cell == cell else {
      throw DeviceSampleError("Start device sampling for this trial before stopping it.")
    }
    let elapsed = trial.start.duration(to: source.now()) / .seconds(1)
    trial.worker.cancel()
    let capture = await trial.worker.value
    current = nil
    let report = DeviceReport(cell: cell, duration: elapsed, capture: capture)
    try report.write(to: directory.appendingPathComponent(resultFilename))
    if let failure = capture.failure { throw DeviceSampleError(failure) }
    log.info("device.sampling_finished samples=\(capture.samples.count, privacy: .public)")
  }
}

// MARK: - DeviceSampleSource

struct DeviceSampleSource: Sendable {
  let fetch: @Sendable () async throws -> Data
  let now: @Sendable () -> ContinuousClock.Instant
  let waitForPoll: @Sendable () async throws -> Void
  let thermalState: @Sendable () -> String

  static let macmon = DeviceSampleSource(
    fetch: {
      guard let endpoint = URL(string: "http://127.0.0.1:8765/json") else {
        throw DeviceSampleError("The macmon endpoint URL is invalid.")
      }
      let timeout: TimeInterval = 2
      let success = 200
      let request = URLRequest(
        url: endpoint, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
      let (data, response) = try await URLSession.shared.data(for: request)
      guard let http = response as? HTTPURLResponse, http.statusCode == success else {
        throw DeviceSampleError("macmon did not return a successful HTTP response on port 8765.")
      }
      return data
    },
    now: { .now },
    waitForPoll: {
      let (ticks, sink) = AsyncStream<Void>.makeStream()
      DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + .seconds(1)) {
        sink.finish()
      }
      var iterator = ticks.makeAsyncIterator()
      _ = await iterator.next()
    },
    thermalState: {
      switch ProcessInfo.processInfo.thermalState {
      case .nominal: "nominal"
      case .fair: "fair"
      case .serious: "serious"
      case .critical: "critical"
      @unknown default: "unknown"
      }
    })

  func read() async throws -> DeviceFrame {
    let interval = signposter.beginInterval("DeviceSample", id: signposter.makeSignpostID())
    defer { signposter.endInterval("DeviceSample", interval) }
    let data = try await fetch()
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let frame = try decoder.decode(DeviceFrame.self, from: data)
    let format = Date.ISO8601FormatStyle(includingFractionalSeconds: frame.timestamp.contains("."))
    _ = try format.parse(frame.timestamp)
    return frame
  }

  func collect(initial: DeviceFrame, origin: ContinuousClock.Instant) async -> DeviceCapture {
    var result = DeviceCapture()
    result.record(initial, elapsed: 0, thermal: thermalState())
    while !Task.isCancelled {
      do {
        try await waitForPoll()
        try Task.checkCancellation()
        let frame = try await read()
        try Task.checkCancellation()
        let elapsed = origin.duration(to: now()) / .seconds(1)
        result.record(frame, elapsed: elapsed, thermal: thermalState())
      } catch {
        if Task.isCancelled { break }
        result.failure = DeviceSampleError(error).message
        result.failedAt = origin.duration(to: now()) / .seconds(1)
        break
      }
    }
    return result
  }
}

// MARK: - DeviceFrame

struct DeviceFrame: Decodable, Sendable {
  struct Hardware: Codable, Sendable {
    let chipName: String
    let macModel: String
    let gpuCores: Int
  }

  struct Memory: Decodable, Sendable {
    let ramTotal: UInt64
    let ramUsage: UInt64
    let swapUsage: UInt64
    let pressurePercent: Double?
  }

  struct Temperature: Decodable, Sendable {
    let cpuTempAvg: Double?
    let gpuTempAvg: Double?
  }

  let timestamp: String
  let soc: Hardware
  let memory: Memory
  let temp: Temperature
  let cpuPower: Double
  let gpuPower: Double
  let anePower: Double
  let sysPower: Double
  let gpuMemInUse: UInt64?
  let gpuMemAlloc: UInt64?
  let diskRead: UInt64?
  let diskWrite: UInt64?

  var readings: [String: Double] {
    var values = [
      "ramUsedBytes": Double(memory.ramUsage),
      "swapUsedBytes": Double(memory.swapUsage),
      "cpuWatts": cpuPower,
      "gpuWatts": gpuPower,
      "aneWatts": anePower,
    ]
    values["gpuMemoryInUseBytes"] = gpuMemInUse.map { Double($0) }
    values["gpuMemoryAllocatedBytes"] = gpuMemAlloc.map { Double($0) }
    values["memoryPressurePercent"] = memory.pressurePercent
    values["cpuCelsius"] = temp.cpuTempAvg
    values["gpuCelsius"] = temp.gpuTempAvg
    // macmon reports zero when it cannot estimate total system power.
    if sysPower > 0 { values["estimatedSystemWatts"] = sysPower }
    values["diskReadBytesPerSecond"] = diskRead.map { Double($0) }
    values["diskWriteBytesPerSecond"] = diskWrite.map { Double($0) }
    return values
  }
}

// MARK: - DeviceCapture

struct DeviceCapture: Sendable {
  struct Sample: Codable, Sendable {
    let elapsedSeconds: Double
    let macmonResponseTimestamp: String
    let thermalState: String
    let readings: [String: Double]
  }

  private var timestamps = Set<String>()
  private(set) var hardware: DeviceFrame.Hardware?
  private(set) var ramBytes: UInt64?
  private(set) var samples: [Sample] = []
  private(set) var polls = 0
  var failure: String?
  var failedAt: Double?

  init(failure: String? = nil) {
    self.failure = failure
  }

  mutating func record(_ frame: DeviceFrame, elapsed: Double, thermal: String) {
    polls += 1
    guard timestamps.insert(frame.timestamp).inserted else { return }
    hardware = frame.soc
    ramBytes = frame.memory.ramTotal
    samples.append(
      Sample(
        elapsedSeconds: elapsed,
        macmonResponseTimestamp: frame.timestamp,
        thermalState: thermal,
        readings: frame.readings))
    log.debug("device.sampled seconds=\(elapsed, privacy: .public)")
  }
}

// MARK: - DeviceReport

struct DeviceReport: Encodable {
  struct Statistic: Encodable {
    let observedSeconds: Double
    let timeWeightedMean: Double
    let peak: Double
  }

  let model: String
  let variant: String
  let prompt: String
  let hardware: DeviceFrame.Hardware?
  let ramBytes: UInt64?
  let operatingSystem: String
  let scope = "host"
  let source = "macmon /json and ProcessInfo.thermalState"
  let durationSeconds: Double
  let successfulPolls: Int
  let samples: [DeviceCapture.Sample]
  let summary: [String: Statistic]
  let failure: String?

  init(cell: BenchCell, duration: Double, capture: DeviceCapture) {
    model = cell.model.id
    variant = cell.variant.name
    prompt = cell.promptFilename
    hardware = capture.hardware
    ramBytes = capture.ramBytes
    operatingSystem = ProcessInfo.processInfo.operatingSystemVersionString
    durationSeconds = duration
    successfulPolls = capture.polls
    // A poll can finish between the stop timestamp and cancellation of the sampling task.
    let end = min(duration, capture.failedAt ?? duration)
    samples = capture.samples.filter { $0.elapsedSeconds <= end }
    failure = capture.failure
    summary = Self.summarize(samples, until: end)
  }

  // macmon timestamps the HTTP response. Use monotonic time between polls to weight the
  // latest available values through the end of the trial or the first failed poll.
  private static func summarize(
    _ samples: [DeviceCapture.Sample], until end: Double
  ) -> [String: Statistic] {
    var totals: [String: WeightedReading] = [:]
    for (index, sample) in samples.enumerated() {
      let next = index + 1
      let stop = next < samples.count ? samples[next].elapsedSeconds : end
      let seconds = stop - sample.elapsedSeconds
      guard seconds > 0 else { continue }
      for (key, value) in sample.readings {
        totals[key, default: WeightedReading()].add(value: value, seconds: seconds)
      }
    }
    return totals.mapValues { reading in
      Statistic(
        observedSeconds: reading.duration,
        timeWeightedMean: reading.sum / reading.duration,
        peak: reading.peak)
    }
  }

  func write(to file: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(self).write(to: file, options: .atomic)
    if let failure {
      log.error("device.sampling_failed reason=\(failure, privacy: .public)")
    }
  }
}

// MARK: - WeightedReading

private struct WeightedReading {
  var duration: Double = 0
  var sum: Double = 0
  var peak: Double = -.infinity

  mutating func add(value: Double, seconds: Double) {
    duration += seconds
    sum += value * seconds
    peak = max(peak, value)
  }
}

// MARK: - DeviceSampleError

private struct DeviceSampleError: LocalizedError {
  let message: String
  var errorDescription: String? { message }

  init(_ message: String) {
    self.message = message
  }

  init(_ error: Error) {
    if let known = error as? Self {
      self = known
    } else {
      message = "Cannot read macmon on localhost:8765. \(error.localizedDescription)"
    }
  }
}
