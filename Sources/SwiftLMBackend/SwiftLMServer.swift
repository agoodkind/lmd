//
//  SwiftLMServer.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import SwiftLMCore
import Synchronization

private let log = AppLogger.logger(category: "SwiftLMServer")

/// Signposter for long operations (model spawn, process teardown).
/// Emits intervals under category "Performance" so Instruments and
/// xctrace can profile model-load latency without console grepping.
private let signposter = AppLogger.signposter()

// MARK: - Configuration

/// Immutable configuration for a SwiftLM subprocess.
public struct SwiftLMServerConfig: Sendable {
  public static let defaultReadyTimeout: TimeInterval = 300

  /// Absolute path to the SwiftLM binary.
  public let binaryPath: String
  /// localhost by default. Only change when binding to another interface.
  public let host: String
  /// TCP port the server listens on.
  public let port: Int
  /// Optional path where stdout/stderr from SwiftLM gets appended.
  public let logFilePath: String?
  /// Time to wait for `/v1/models` to answer 200..499.
  public let readyTimeout: TimeInterval
  public let promptLimit: Int?

  public init(
    binaryPath: String,
    host: String = "localhost",
    port: Int = 5_413,
    logFilePath: String? = nil,
    readyTimeout: TimeInterval = SwiftLMServerConfig.defaultReadyTimeout,
    promptLimit: Int? = nil
  ) {
    self.binaryPath = binaryPath
    self.host = host
    self.port = port
    self.logFilePath = logFilePath
    self.readyTimeout = readyTimeout
    self.promptLimit = promptLimit
  }

  func contextArguments(size: Int?) -> [String] {
    var arguments: [String] = []
    if let size { arguments += ["--ctx-size", String(size)] }
    // SwiftLM counts rendered tokens before prefill, including chat templates and media.
    if let limit = [size, promptLimit].compactMap(\.self).min() {
      arguments += ["--generation-prompt-limit", String(limit)]
    }
    return arguments
  }
}

// MARK: - Errors

/// Failure modes for ``SwiftLMServer``.
public enum SwiftLMServerError: Error, Equatable, CustomStringConvertible {
  /// The binary path did not exist or was not executable.
  case binaryNotFound(String)
  /// The server process exited before its HTTP surface became ready.
  case exitedBeforeReady(model: String)
  /// The child reported that the selected port was already in use.
  case portConflict(port: Int)
  /// The server did not answer `/v1/models` within the timeout.
  case readyTimeout(model: String, seconds: TimeInterval)

  public var description: String {
    switch self {
    case .exitedBeforeReady(let model):
      return "SwiftLM child for \(model) exited before it became ready"
    case .portConflict(let port):
      return "SwiftLM child could not bind loopback port \(port) because it is in use"
    case let .readyTimeout(model, seconds):
      return "SwiftLM child for \(model) did not become ready within \(seconds)s"
    case .binaryNotFound(let path):
      return "SwiftLM binary is missing or cannot be run at \(path)"
    }
  }
}

// MARK: - SwiftLMServer

/// Supervises a single SwiftLM subprocess.
///
/// The class owns the process, forwards its stdout and stderr to a log
/// file, polls the `/v1/models` endpoint until it responds, and provides
/// a graceful `stop()` that falls back to `SIGKILL` after a timeout.
///
/// A server instance is single-use. Start it once, use it, stop it, then
/// create a fresh instance for the next model.
public final class SwiftLMServer {
  /// The HuggingFace ID or local path passed to SwiftLM via `--model`.
  public let model: String
  /// Whether to pass SwiftLM's `--thinking` flag.
  public let thinking: Bool
  /// Optional sliding-window context size. `nil` uses the model default.
  public let contextSize: Int?
  public let chatOptions: ChatLoadOptions?

  public let config: SwiftLMServerConfig

  /// The underlying process, once `start()` has been called.
  public private(set) var process: Process?
  /// Pipe owning the server's stdout. Never nil after a successful `start()`.
  public private(set) var stdoutPipe: Pipe?
  /// Pipe owning the server's stderr.
  public private(set) var stderrPipe: Pipe?

  private let processExited = DispatchSemaphore(value: 0)

  /// Optional plain-text sink for lifecycle messages. Structured events
  /// for this class flow through the shared `os.Logger` under category
  /// `SwiftLMServer`.
  private let logSink: @Sendable (String) -> Void

  @preconcurrency
  public init(
    model: String,
    thinking: Bool = false,
    contextSize: Int? = nil,
    config: SwiftLMServerConfig,
    chatOptions: ChatLoadOptions? = nil,
    log: @escaping @Sendable (String) -> Void = { _ in }
  ) {
    self.model = model
    self.thinking = thinking
    self.contextSize = contextSize
    self.chatOptions = chatOptions
    self.config = config
    self.logSink = log
  }

  // MARK: - Lifecycle

  /// Reserve a fresh port after a typed bind conflict within one startup deadline.
  public static func startOnFreshPort(
    model: String,
    timeout: TimeInterval = SwiftLMServerConfig.defaultReadyTimeout,
    now: () -> ContinuousClock.Instant = { .now },
    reservePort: () throws -> Int,
    launch: (Int, ContinuousClock.Instant) throws -> SwiftLMServer
  ) throws -> SwiftLMServer {
    let deadline = now() + .seconds(timeout)
    var retries = 2
    while true {
      try Task.checkCancellation()
      guard now() < deadline else {
        throw SwiftLMServerError.readyTimeout(model: model, seconds: timeout)
      }
      let port = try reservePort()
      do {
        return try launch(port, deadline)
      } catch SwiftLMServerError.portConflict(let port) where retries > 0 {
        retries -= 1
        log.notice(
          "server.port_conflict port=\(port, privacy: .public) retries=\(retries, privacy: .public)"
        )
      }
    }
  }

  /// Spawn the SwiftLM process.
  ///
  /// - Throws: ``SwiftLMServerError/binaryNotFound(_:)`` if the binary
  ///   path does not exist, or any error thrown by `Process.run()`.
  public func start() throws {
    let span = signposter.beginInterval("server.start", id: signposter.makeSignpostID())
    defer { signposter.endInterval("server.start", span) }
    guard FileManager.default.isExecutableFile(atPath: config.binaryPath) else {
      throw SwiftLMServerError.binaryNotFound(config.binaryPath)
    }
    let p = Process()
    p.launchPath = config.binaryPath
    // MLX looks for default.metallib relative to cwd, so cd into the binary's dir.
    p.currentDirectoryURL = URL(
      fileURLWithPath: (config.binaryPath as NSString).deletingLastPathComponent)

    var args = ["--model", model, "--port", "\(config.port)", "--host", config.host]
    if thinking {
      args.append("--thinking")
    }
    args += config.contextArguments(size: contextSize)
    if let chatOptions {
      args += chatOptions.swiftLMArguments(for: model)
    }
    p.arguments = args
    let exitSignal = processExited
    p.terminationHandler = { _ in
      _ = exitSignal.signal()
    }

    let so = Pipe()
    let se = Pipe()
    p.standardOutput = so
    p.standardError = se
    self.stdoutPipe = so
    self.stderrPipe = se

    // Mirror stdout/stderr to the configured log file, in append mode.
    if let logPath = config.logFilePath {
      attachLogFile(path: logPath, stdout: so, stderr: se)
    }

    try p.run()
    self.process = p
    log.notice(
      "server.spawned pid=\(p.processIdentifier, privacy: .public) model=\(self.model, privacy: .public) port=\(self.config.port, privacy: .public)"
    )
    logSink("swiftlm-server pid=\(p.processIdentifier) model=\(model) port=\(config.port)")
  }

  /// Poll `/v1/models` until the server responds or the timeout elapses.
  ///
  /// - Returns: `true` if the server became ready, `false` if the timeout
  ///   expired or the process exited first.
  public func waitReady() -> Bool {
    do {
      try requireReady()
      return true
    } catch {
      log.debug("server.readiness_failed error=\(String(describing: error), privacy: .public)")
      return false
    }
  }

  /// Poll `/v1/models` and report a child exit separately from a timeout.
  public func requireReady(until startupDeadline: ContinuousClock.Instant? = nil) throws {
    let deadline = startupDeadline ?? (ContinuousClock.now + .seconds(config.readyTimeout))
    guard let url = URL(string: "http://\(config.host):\(config.port)/v1/models") else {
      throw SwiftLMServerError.readyTimeout(model: model, seconds: config.readyTimeout)
    }
    while true {
      try Task.checkCancellation()
      guard isRunning else {
        if let process, process.terminationReason == .exit, process.terminationStatus == EADDRINUSE
        {
          throw SwiftLMServerError.portConflict(port: config.port)
        }
        log.error("server.exited_before_ready model=\(self.model, privacy: .public)")
        logSink("swiftlm-server exited before ready: model=\(model)")
        throw SwiftLMServerError.exitedBeforeReady(model: model)
      }
      let remaining = ContinuousClock.now.duration(to: deadline) / .seconds(1)
      guard remaining > 0 else {
        throw SwiftLMServerError.readyTimeout(model: model, seconds: config.readyTimeout)
      }
      let sem = DispatchSemaphore(value: 0)
      let ok = Mutex(false)
      let probeTimeout: TimeInterval = 2
      var req = URLRequest(url: url, timeoutInterval: min(probeTimeout, remaining))
      req.httpMethod = "GET"
      let probe = URLSession.shared.dataTask(with: req) { _, resp, _ in
        if let http = resp as? HTTPURLResponse, (200..<500).contains(http.statusCode) {
          ok.withLock { $0 = true }
        }
        sem.signal()
      }
      probe.resume()
      let responseWait: TimeInterval = 3
      if sem.wait(timeout: .now() + min(responseWait, remaining)) == .timedOut { probe.cancel() }
      try Task.checkCancellation()
      if ok.withLock({ $0 }), isRunning, ContinuousClock.now < deadline { return }
      let pause = min(1, ContinuousClock.now.duration(to: deadline) / .seconds(1))
      if pause > 0 { _ = processExited.wait(timeout: .now() + pause) }
    }
  }

  /// Terminate the process. Sends SIGTERM, then SIGKILL after 30 seconds.
  public func stop() {
    guard let p = process else { return }
    if p.isRunning {
      p.terminate()
      let deadline = Date().addingTimeInterval(30)
      while p.isRunning, Date() < deadline {
        Thread.sleep(forTimeInterval: 0.2)
      }
      if p.isRunning {
        kill(p.processIdentifier, SIGKILL)
      }
    }
    stdoutPipe?.fileHandleForReading.readabilityHandler = nil
    stderrPipe?.fileHandleForReading.readabilityHandler = nil
    process = nil
    log.notice("server.stopped model=\(self.model, privacy: .public)")
    logSink("swiftlm-server stopped model=\(model)")
  }

  /// Kill the process immediately with SIGKILL, skipping the graceful wait.
  /// Used on eviction and signal-driven shutdown, where reclaiming the model's
  /// memory fast matters more than a clean drain, and where a 30 s wait would
  /// exceed the broker's grace window and orphan the child.
  public func terminateNow() {
    guard let p = process else { return }
    if p.isRunning {
      kill(p.processIdentifier, SIGKILL)
    }
    stdoutPipe?.fileHandleForReading.readabilityHandler = nil
    stderrPipe?.fileHandleForReading.readabilityHandler = nil
    process = nil
    log.notice("server.terminated_now model=\(self.model, privacy: .public)")
  }

  /// True while the underlying process is alive.
  public var isRunning: Bool {
    process?.isRunning ?? false
  }

  private func attachLogFile(path: String, stdout: Pipe, stderr: Pipe) {
    let logURL = URL(fileURLWithPath: path)
    let directoryURL = logURL.deletingLastPathComponent()
    do {
      try FileManager.default.createDirectory(
        at: directoryURL,
        withIntermediateDirectories: true
      )
    } catch {
      log.error(
        "server.log_file_prepare_failed path=\(path, privacy: .public) err=\(String(describing: error), privacy: .public)"
      )
      return
    }

    let fd = open(path, O_WRONLY | O_APPEND | O_CREAT, 0o644)
    guard fd >= 0 else {
      let errorNumber = errno
      log.error(
        "server.log_file_open_failed path=\(path, privacy: .public) errno=\(errorNumber, privacy: .public)"
      )
      return
    }

    let logFileHandle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    // Capture the subprocess output best-effort. Writing through the raw file
    // descriptor returns an error instead of raising the uncaught NSException
    // that FileHandle.write throws, so a write failure (for example ENOSPC when
    // APFS local snapshots fill the volume) drops the chunk rather than crashing
    // the whole daemon.
    stdout.fileHandleForReading.readabilityHandler = { handle in
      appendBestEffort(handle.availableData, to: logFileHandle.fileDescriptor)
    }
    stderr.fileHandleForReading.readabilityHandler = { handle in
      appendBestEffort(handle.availableData, to: logFileHandle.fileDescriptor)
    }
    log.notice("server.log_file_attached path=\(path, privacy: .public)")
  }
}

/// Append `data` to an open file descriptor best-effort. Unlike
/// `FileHandle.write`, the POSIX `write` returns an error instead of raising an
/// uncaught `NSException`, so a failed write (for example `ENOSPC` when the
/// volume is full) drops the chunk rather than terminating the process. `EINTR`
/// is retried; any other error stops this chunk.
private func appendBestEffort(_ data: Data, to fileDescriptor: Int32) {
  guard !data.isEmpty else {
    return
  }
  data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
    guard let base = raw.baseAddress else {
      return
    }
    var offset = 0
    while offset < raw.count {
      let written = write(fileDescriptor, base + offset, raw.count - offset)
      if written > 0 {
        offset += written
        continue
      }
      if written == -1, errno == EINTR {
        continue
      }
      break
    }
  }
}
