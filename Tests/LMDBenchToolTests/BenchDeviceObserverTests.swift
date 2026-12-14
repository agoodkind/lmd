//
//  BenchDeviceObserverTests.swift
//  LMDBenchToolTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMRuntime
import Synchronization
import XCTest

@testable import LMDBenchTool

final class BenchDeviceObserverTests: XCTestCase {
  private struct Report: Decodable {
    struct Sample: Decodable {
      let elapsedSeconds: Double
      let thermalState: String
      let readings: [String: Double]
    }

    struct Statistic: Decodable {
      let observedSeconds: Double
      let timeWeightedMean: Double
      let peak: Double
    }

    struct Hardware: Decodable {
      let chipName: String
    }

    let hardware: Hardware?
    let ramBytes: UInt64?
    let scope: String
    let durationSeconds: Double
    let successfulPolls: Int
    let samples: [Sample]
    let summary: [String: Statistic]
    let failure: String?
  }

  private let cell = BenchCell(
    model: BenchModelSpec(id: "tiny"),
    variant: BenchVariant(name: "greedy", promptGlob: "*.txt"),
    promptFilename: "sample.txt")

  private func outputDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    return url
  }

  private func report(_ directory: URL) throws -> Report {
    let data = try Data(contentsOf: directory.appendingPathComponent("device.json"))
    return try JSONDecoder().decode(Report.self, from: data)
  }

  func testWeightsEachPollThroughStopAndSkipsDuplicateTimestamps() async throws {
    let directory = try outputDirectory()
    let origin = ContinuousClock.now
    let seconds = Mutex(0)
    let ready = AsyncStream<Void>.makeStream()
    let ticks = AsyncStream<Void>.makeStream()
    let source = DeviceSampleSource(
      fetch: { Self.sample(seconds.withLock { $0 }) },
      now: { origin.advanced(by: .seconds(seconds.withLock { $0 })) },
      waitForPoll: {
        ready.continuation.yield(())
        var iterator = ticks.stream.makeAsyncIterator()
        _ = await iterator.next()
      },
      thermalState: { seconds.withLock { $0 < 3 ? "nominal" : "fair" } })
    let observer = BenchDeviceObserver(source: source)
    var waiting = ready.stream.makeAsyncIterator()
    try await observer.start(cell: cell, directory: directory)
    _ = await waiting.next()
    for time in [1, 2, 3] {
      seconds.withLock { $0 = time }
      ticks.continuation.yield(())
      _ = await waiting.next()
    }
    seconds.withLock { $0 = 7 }
    try await observer.stop(cell: cell, directory: directory)

    let device = try report(directory)
    expect(device.scope) == "host"
    expect(device.hardware?.chipName) == "Apple M5 Max"
    expect(device.ramBytes) == 137_438_953_472
    expect(device.successfulPolls) == 4
    expect(device.durationSeconds) == 7
    expect(device.samples.map(\.elapsedSeconds)) == [0, 2, 3]
    expect(device.samples.map(\.thermalState)) == ["nominal", "nominal", "fair"]
    expect(device.samples.first?.readings["cpuCelsius"]) == 51.5
    expect(device.samples.first?.readings["gpuMemoryInUseBytes"]) == 320
    expect(device.summary["diskReadBytesPerSecond"]?.timeWeightedMean) == 56
    expect(device.summary["diskWriteBytesPerSecond"]?.observedSeconds) == 3
    expect(device.summary["estimatedSystemWatts"]?.timeWeightedMean) == 32
    expect(device.summary["cpuWatts"]?.peak) == 10
    expect(device.summary["aneWatts"]?.timeWeightedMean) == 0
    expect(device.summary["gpuCelsius"]?.peak) == nil
    expect(device.failure) == nil
  }

  func testPollCompletingAfterStopCannotExtendTheLastReading() throws {
    let stop = 1.043593209
    let late = 1.043593417
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    var capture = DeviceCapture()
    let first = try decoder.decode(DeviceFrame.self, from: Self.sample(0))
    let last = try decoder.decode(DeviceFrame.self, from: Self.sample(3))
    capture.record(first, elapsed: 0, thermal: "nominal")
    capture.record(last, elapsed: late, thermal: "fair")

    let report = DeviceReport(cell: cell, duration: stop, capture: capture)
    expect(report.samples.map(\.elapsedSeconds)) == [0]
    expect(report.durationSeconds) == stop
    expect(report.summary["estimatedSystemWatts"]?.observedSeconds) == stop
    expect(report.summary["estimatedSystemWatts"]?.timeWeightedMean) == 16
  }

  func testMissingRequiredFieldsReportFailureWithoutInventingValues() async throws {
    let directory = try outputDirectory()
    let source = DeviceSampleSource(
      fetch: { Data(#"{"timestamp":"2026-12-14T00:00:00Z"}"#.utf8) },
      now: { .now },
      waitForPoll: { throw CancellationError() },
      thermalState: { "nominal" })
    let observer = BenchDeviceObserver(source: source)
    let trial = cell
    await expect { try await observer.start(cell: trial, directory: directory) }.to(throwError())
    let device = try report(directory)
    expect(device.failure).to(contain("macmon"))
    expect(device.samples).to(beEmpty())
    expect(device.summary).to(beEmpty())
  }

  private static func sample(_ seconds: Int) -> Data {
    let stamp = seconds < 2 ? 0 : seconds
    let rate = seconds < 3 ? 28 : 77
    let power = seconds < 3 ? 16 : 44
    let writes = seconds < 3 ? "200" : "null"
    return Data(
      """
      {
        "timestamp":"2026-12-14T00:00:0\(stamp).123456+00:00",
        "soc":{"chip_name":"Apple M5 Max","mac_model":"Mac17,7","gpu_cores":40},
        "memory":{"ram_total":137438953472,"ram_usage":512,"swap_usage":0},
        "temp":{"cpu_temp_avg":51.5,"gpu_temp_avg":null},
        "cpu_power":10,"gpu_power":1,"ane_power":0,"sys_power":\(power),
        "disk_read":\(rate),"disk_write":\(writes),"gpu_mem_in_use":320
      }
      """.utf8)
  }
}
