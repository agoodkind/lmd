//
//  InferenceProcess.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import SwiftLMMonitor

private let log = AppLogger.logger(category: "InferenceProcess")

struct InferenceFailure: LocalizedError {
  let errorDescription: String?

  init(_ message: String) { errorDescription = message }
}

// MARK: - InferenceProcess

enum InferenceProcess {
  static let scratch = URL(fileURLWithPath: "/Volumes/Scratch/tmp", isDirectory: true)
  private static let reserveGiB: Int64 = 20
  private static let bytesPerGiB: Int64 = 1_073_741_824
  private static let errorTailBytes = 8_192
  private static let reserve = reserveGiB * bytesPerGiB
  private static let warningGiB: Int64 = 22
  private static let normalPressure: UInt32 = 1
  private static let terminationGraceSeconds = 5
  private static let sampleInterval = 0.1

  static func availableMemory() throws -> Int64 {
    guard let snapshot = AvailableMemory.readKernel() else {
      throw InferenceFailure("Cannot read the kernel memory counters. Inference QA stopped.")
    }
    return snapshot.availableBytes
  }

  @discardableResult
  static func checkMemory() throws -> Int64 {
    try checkMemory(availableMemory(), pressure: memoryPressure())
  }

  static func memoryPressure() throws -> UInt32 {
    var pressure: UInt32 = 0
    var size = MemoryLayout<UInt32>.size
    guard sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nil, 0) == 0,
      size == MemoryLayout<UInt32>.size
    else { throw InferenceFailure("Cannot read the host memory pressure. System error \(errno).") }
    return pressure
  }

  @discardableResult
  static func checkMemory(_ available: Int64, pressure: UInt32) throws -> Int64 {
    guard available >= reserve else {
      throw InferenceFailure("Inference QA requires 20 GiB available. Measured \(available) bytes.")
    }
    guard pressure == normalPressure else {
      throw InferenceFailure(
        "Host memory pressure reached level \(pressure). Inference QA stopped.")
    }
    guard available > warningGiB * bytesPerGiB else {
      throw InferenceFailure(
        "Available memory is within 2 GiB of the reserve. Inference QA stopped.")
    }
    return available
  }

  static func run(
    _ executable: URL,
    _ arguments: [String],
    directory: URL? = nil,
    environment: [String: String] = [:],
    output: URL? = nil
  ) throws -> Data {
    _ = try checkMemory()
    log.debug("inference.process_capture executable=\(executable.path, privacy: .public)")
    let captured = scratch.appendingPathComponent(UUID().uuidString)
    let destination = output ?? captured
    defer {
      if output == nil {
        do { try FileManager.default.removeItem(at: captured) } catch {
          log.error(
            "inference.capture_cleanup_failed error=\(error.localizedDescription, privacy: .public)"
          )
        }
      }
    }
    guard FileManager.default.createFile(atPath: destination.path, contents: nil) else {
      throw InferenceFailure("Cannot create process output at \(destination.path).")
    }
    let handle = try FileHandle(forWritingTo: destination)
    defer { close(handle) }
    let process = configured(executable, arguments, directory: directory, environment: environment)
    process.standardOutput = handle
    process.standardError = handle
    try wait(process)
    let data = try Data(contentsOf: destination)
    guard process.terminationStatus == 0 else {
      throw InferenceFailure(
        "\(executable.lastPathComponent) exited with status \(process.terminationStatus). "
          + (String(bytes: data.suffix(errorTailBytes), encoding: .utf8)
            ?? "Read \(destination.path)."))
    }
    return data
  }

  static func configured(
    _ executable: URL,
    _ arguments: [String],
    directory: URL? = nil,
    environment: [String: String] = [:]
  ) -> Process {
    log.debug("inference.process_configured executable=\(executable.path, privacy: .public)")
    let process = Process()
    process.executableURL = executable
    process.arguments = arguments
    process.currentDirectoryURL = directory
    var settings = ProcessInfo.processInfo.environment.merging(environment) { _, value in value }
    settings["TMPDIR"] = scratch.path
    process.environment = settings
    return process
  }

  static func wait(_ process: Process) throws {
    _ = try checkMemory()
    log.debug(
      "inference.process_started executable=\(process.executableURL?.path ?? "", privacy: .public)")
    let completion = DispatchSemaphore(value: 0)
    process.terminationHandler = { _ in completion.signal() }
    try process.run()
    let pid = process.processIdentifier
    let ownsGroup = Darwin.getpgid(pid) == pid
    while completion.wait(timeout: .now() + sampleInterval) == .timedOut {
      do {
        try Task.checkCancellation()
        _ = try checkMemory()
      } catch {
        try stop(process, ownsGroup: ownsGroup)
        throw error
      }
    }
  }

  private static func stop(_ process: Process, ownsGroup: Bool) throws {
    let pid = process.processIdentifier
    if !ownsGroup, !process.isRunning { return }
    let target = ownsGroup ? -pid : pid
    log.debug("inference.process_stopping pid=\(pid, privacy: .public)")
    try signalProcess(target, with: SIGTERM)
    if waitForExit(target) { return }
    try signalProcess(target, with: SIGKILL)
    guard waitForExit(target) else {
      throw InferenceFailure("Inference QA could not stop process \(pid) and its children.")
    }
  }

  private static func signalProcess(_ target: pid_t, with signal: Int32) throws {
    guard Darwin.kill(target, signal) == 0 || errno == ESRCH else {
      throw InferenceFailure(
        "Cannot send signal \(signal) to process target \(target). System error \(errno).")
    }
  }

  private static func waitForExit(_ target: pid_t) -> Bool {
    let completed = DispatchSemaphore(value: 0)
    let timer = DispatchSource.makeTimerSource()
    timer.schedule(deadline: .now(), repeating: sampleInterval)
    timer.setEventHandler {
      if Darwin.kill(target, 0) != 0, errno == ESRCH { completed.signal() }
    }
    timer.resume()
    defer { timer.cancel() }
    return completed.wait(timeout: .now() + .seconds(terminationGraceSeconds)) == .success
  }

  static func close(_ handle: FileHandle) {
    do { try handle.close() } catch {
      log.error("inference.file_close_failed error=\(error.localizedDescription, privacy: .public)")
    }
  }

  static func ticks(every interval: DispatchTimeInterval) -> AsyncStream<Void> {
    AsyncStream(bufferingPolicy: .bufferingNewest(1)) { continuation in
      let timer = DispatchSource.makeTimerSource()
      timer.schedule(deadline: .now() + interval, repeating: interval)
      timer.setEventHandler { continuation.yield(()) }
      continuation.onTermination = { _ in timer.cancel() }
      timer.resume()
    }
  }
}
