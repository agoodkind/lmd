//
//  Shell.swift
//  LMDToolSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#endif

// MARK: - Shell

/// Minimal subprocess runner for repository tools and their tests.
public enum Shell {
  public static let launchFailureStatus: Int32 = 127
  private static let maxLaunchAttempts = 5
  private static let readChunkByteCount = 65_536
  private static let terminateGraceSeconds: Double = 1.0

  public struct Result: Sendable {
    public let status: Int32
    public let stdout: String
    public let stderr: String

    public var combined: String { stdout + stderr }

    public init(status: Int32, stdout: String, stderr: String) {
      self.status = status
      self.stdout = stdout
      self.stderr = stderr
    }
  }

  public struct ForwardingStreamingResult: Sendable {
    public let status: Int32
    public let stdout: String
    public let stderr: String
    public let timedOut: Bool

    public var combined: String { stdout + stderr }

    public init(status: Int32, stdout: String, stderr: String, timedOut: Bool) {
      self.status = status
      self.stdout = stdout
      self.stderr = stderr
      self.timedOut = timedOut
    }
  }

  @discardableResult
  public static func run(
    _ executable: String,
    _ arguments: [String] = [],
    environment: [String: String] = [:]
  ) -> Result {
    Output.debug("Shell.run \(executable) \(arguments.joined(separator: " "))")
    let captured = runCapturing(
      executable,
      arguments,
      environment: environment,
      forwardOutput: false,
      timeoutSeconds: 0)
    return Result(status: captured.status, stdout: captured.stdout, stderr: captured.stderr)
  }

  @discardableResult
  public static func runForwardingOutput(
    _ executable: String,
    _ arguments: [String] = [],
    environment: [String: String] = [:]
  ) -> Int32 {
    Output.debug("Shell.runForwardingOutput \(executable) \(arguments.joined(separator: " "))")
    var launchError: Error?
    guard
      let process = startWithRetry(
        {
          let process = Process()
          process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
          process.arguments = [executable] + arguments
          if let childEnv = mergedEnvironment(environment) {
            process.environment = childEnv
          }
          return process
        }, launchError: &launchError)
    else {
      let message = launchError.map { "\($0)" } ?? "Shell.runForwardingOutput: launch failed"
      Output.error(message)
      return launchFailureStatus
    }
    process.waitUntilExit()
    return process.terminationStatus
  }

  @discardableResult
  public static func runWritingOutput(
    _ executable: String,
    _ arguments: [String],
    toFile path: String,
    environment: [String: String] = [:]
  ) -> Int32 {
    Output.debug("Shell.runWritingOutput \(executable) \(arguments.joined(separator: " "))")
    let fileURL = URL(fileURLWithPath: path)
    FileManager.default.createFile(atPath: fileURL.path, contents: nil)
    let handle: FileHandle
    do {
      handle = try FileHandle(forWritingTo: fileURL)
    } catch {
      Output.error("Shell.runWritingOutput open failed path=\(path) error=\(error)")
      return launchFailureStatus
    }
    defer {
      do {
        try handle.close()
      } catch {
        Output.warning("Shell.runWritingOutput close failed path=\(path) error=\(error)")
      }
    }
    var launchError: Error?
    guard
      let process = startWithRetry(
        {
          let process = Process()
          process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
          process.arguments = [executable] + arguments
          if let childEnv = mergedEnvironment(environment) {
            process.environment = childEnv
          }
          process.standardOutput = handle
          process.standardError = handle
          return process
        }, launchError: &launchError)
    else {
      let message = launchError.map { "\($0)" } ?? "Shell.runWritingOutput: launch failed"
      Output.error(message)
      return launchFailureStatus
    }
    process.waitUntilExit()
    return process.terminationStatus
  }

  @discardableResult
  public static func runForwardingAndCapturingStreaming(
    _ executable: String,
    _ arguments: [String] = [],
    environment: [String: String] = [:],
    timeoutSeconds: Double = 0
  ) -> ForwardingStreamingResult {
    Output.debug(
      "Shell.runForwardingAndCapturingStreaming \(executable) "
        + arguments.joined(separator: " "))
    return runCapturing(
      executable,
      arguments,
      environment: environment,
      forwardOutput: true,
      timeoutSeconds: timeoutSeconds)
  }

  private static func runCapturing(
    _ executable: String,
    _ arguments: [String],
    environment: [String: String],
    forwardOutput: Bool,
    timeoutSeconds: Double
  ) -> ForwardingStreamingResult {
    Output.debug("Shell.runCapturing executable=\(executable)")
    let finished = DispatchSemaphore(value: 0)
    var launchError: Error?
    guard
      let process = startWithRetry(
        {
          let process = Process()
          process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
          process.arguments = [executable] + arguments
          if let childEnv = mergedEnvironment(environment) {
            process.environment = childEnv
          }
          process.standardOutput = Pipe()
          process.standardError = Pipe()
          process.terminationHandler = { _ in
            finished.signal()
          }
          return process
        }, launchError: &launchError),
      let outPipe = process.standardOutput as? Pipe,
      let errPipe = process.standardError as? Pipe
    else {
      let message = launchError.map { "\($0)" } ?? "Shell: launch failed"
      return ForwardingStreamingResult(
        status: launchFailureStatus, stdout: "", stderr: "\(message)\n", timedOut: false)
    }

    let outCollector = StreamCollector(
      handle: outPipe.fileHandleForReading,
      forwardTo: forwardOutput ? .standardOutput : nil,
      chunkByteCount: readChunkByteCount)
    let errCollector = StreamCollector(
      handle: errPipe.fileHandleForReading,
      forwardTo: forwardOutput ? .standardError : nil,
      chunkByteCount: readChunkByteCount)
    outCollector.start()
    errCollector.start()

    var timedOut = false
    if timeoutSeconds > 0 {
      if finished.wait(timeout: .now() + timeoutSeconds) == .timedOut {
        timedOut = true
        process.terminate()
        if finished.wait(timeout: .now() + terminateGraceSeconds) == .timedOut {
          kill(process.processIdentifier, SIGKILL)
        }
      }
    }
    process.waitUntilExit()
    outCollector.wait()
    errCollector.wait()

    let stdoutText = String(bytes: outCollector.data(), encoding: .utf8) ?? ""
    let stderrText = String(bytes: errCollector.data(), encoding: .utf8) ?? ""
    return ForwardingStreamingResult(
      status: process.terminationStatus,
      stdout: stdoutText,
      stderr: stderrText,
      timedOut: timedOut)
  }

  private static func mergedEnvironment(_ overrides: [String: String]) -> [String: String]? {
    guard !overrides.isEmpty else {
      return nil
    }
    var merged = ProcessInfo.processInfo.environment
    for (key, value) in overrides {
      merged[key] = value
    }
    return merged
  }

  private static func startWithRetry(
    _ makeProcess: () -> Process,
    launchError: inout Error?
  ) -> Process? {
    for attempt in 1...maxLaunchAttempts {
      let process = makeProcess()
      do {
        try process.run()
        return process
      } catch {
        launchError = error
        Output.notice("Shell: launch attempt \(attempt)/\(maxLaunchAttempts) failed: \(error)")
      }
    }
    return nil
  }
}

// MARK: - StreamCollector

private final class StreamCollector: @unchecked Sendable {
  private let handle: FileHandle
  private let forwardTo: FileHandle?
  private let chunkByteCount: Int
  private let lock = NSLock()
  private let group = DispatchGroup()
  private var buffer = Data()

  init(handle: FileHandle, forwardTo: FileHandle?, chunkByteCount: Int) {
    self.handle = handle
    self.forwardTo = forwardTo
    self.chunkByteCount = chunkByteCount
  }

  func start() {
    group.enter()
    DispatchQueue.global(qos: .utility).async { [self] in
      defer { group.leave() }
      while true {
        let chunk: Data
        do {
          guard let read = try handle.read(upToCount: chunkByteCount), !read.isEmpty else {
            break
          }
          chunk = read
        } catch {
          Output.notice("Shell: pipe read failed error=\(error)")
          break
        }
        lock.lock()
        buffer.append(chunk)
        lock.unlock()
        if let forwardTo {
          forwardTo.write(chunk)
        }
      }
      do {
        try handle.close()
      } catch {
        Output.notice("Shell: pipe close failed error=\(error)")
      }
    }
  }

  func wait() {
    group.wait()
  }

  func data() -> Data {
    lock.lock()
    defer { lock.unlock() }
    return buffer
  }
}
