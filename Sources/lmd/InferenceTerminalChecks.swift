//
//  InferenceTerminalChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "InferenceTerminalChecks")

enum InferenceTerminalChecks {
  private static let title = Data("▌ lmd".utf8)
  private static let restore = Data("\u{1B}[?1049l".utf8)
  private static let timeoutSeconds = 12
  private static let interval: Int32 = 100
  private static let chunkSize = 4_096
  private static let height: UInt16 = 40
  private static let width: UInt16 = 120

  static func run(context: InferenceContext, broker: InferenceBroker) async throws {
    log.debug("terminal.checks_started label=\(broker.label, privacy: .public)")
    var checks = InferenceChecks()
    for (signal, name) in [(SIGINT, "INT"), (SIGTERM, "TERM")] {
      try await checks.attempt(name) {
        try checkSignal(signal, name: name, context: context, broker: broker)
      }
    }
    let report = try JSONEncoder().encode(checks.outcomes)
    try report.write(to: context.evidence.appending(path: "tui-checks.json"), options: .atomic)
    try checks.requireSuccess()
  }

  private static func checkSignal(
    _ signal: Int32, name: String, context: InferenceContext, broker: InferenceBroker
  ) throws {
    log.info("terminal.starting signal=\(name, privacy: .public)")
    let output = context.evidence.appending(path: "tui-\(name).log")
    var captured = Data()
    do {
      try launch(broker, signal: signal, captured: &captured)
    } catch {
      let failure = error
      do {
        try captured.write(to: output, options: .atomic)
      } catch {
        log.error(
          "terminal.transcript_write_failed signal=\(name, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
        )
      }
      throw failure
    }
    try captured.write(to: output, options: .atomic)
    try context.require(
      captured.contains(restore), "The TUI did not restore the terminal after SIG\(name)."
    )
    log.notice("terminal.restored signal=\(name, privacy: .public)")
  }

  private static func launch(_ broker: InferenceBroker, signal: Int32, captured: inout Data) throws
  {
    _ = try InferenceProcess.checkMemory()
    let reader = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC)
    guard reader >= 0 else { throw failure("open the PTY") }
    defer { close(reader) }
    let terminal = try openTerminal(reader)
    let process = Process()
    let finished = DispatchSemaphore(value: 0)
    process.terminationHandler = { _ in finished.signal() }
    process.executableURL = broker.products.appending(path: "lmd-tui")
    process.standardInput = terminal
    process.standardOutput = terminal
    process.standardError = terminal
    var environment = ProcessInfo.processInfo.environment
    environment["TERM"] = "xterm-256color"
    environment["HOME"] = broker.home.path
    environment["CFFIXED_USER_HOME"] = broker.home.path
    environment["LMD_CONTROL_SERVICE"] = broker.controlService
    environment["TMPDIR"] = InferenceProcess.scratch.path
    process.environment = environment
    try process.run()
    log.debug("terminal.launched pid=\(process.processIdentifier, privacy: .public)")
    var children = InferenceChildTree(process)
    do {
      try terminal.close()
      try awaitExit(process, reader: reader, signal: signal, finished: finished, output: &captured)
    } catch {
      let failure = error
      do { try children.stop() } catch {
        throw InferenceRunInterruption(
          "\(failure.localizedDescription) TUI cleanup failed. \(error.localizedDescription)")
      }
      throw failure
    }
  }

  private static func awaitExit(
    _ process: Process,
    reader: Int32,
    signal: Int32,
    finished: DispatchSemaphore,
    output: inout Data
  ) throws {
    log.debug("terminal.awaiting_exit pid=\(process.processIdentifier, privacy: .public)")
    let deadline = DispatchTime.now() + .seconds(timeoutSeconds)
    try capture(reader, until: deadline, output: &output, stopAtTitle: true)
    guard process.isRunning, kill(process.processIdentifier, signal) == 0 else {
      throw InferenceFailure("The TUI did not accept signal \(signal).")
    }
    try capture(reader, until: deadline, output: &output, stopAtTitle: false)
    guard finished.wait(timeout: deadline) == .success else {
      throw InferenceFailure("The TUI did not exit within 12 seconds.")
    }
    guard process.terminationReason == .exit, process.terminationStatus == 0 else {
      throw InferenceFailure("The TUI exited abnormally with status \(process.terminationStatus).")
    }
  }

  private static func openTerminal(_ reader: Int32) throws -> FileHandle {
    guard grantpt(reader) == 0, unlockpt(reader) == 0, let name = ptsname(reader) else {
      throw failure("prepare the PTY")
    }
    let childFD = open(name, O_RDWR | O_NOCTTY)
    guard childFD >= 0 else { throw failure("open the child terminal") }
    let handle = FileHandle(fileDescriptor: childFD, closeOnDealloc: true)
    var size = winsize(ws_row: height, ws_col: width, ws_xpixel: 0, ws_ypixel: 0)
    guard ioctl(childFD, UInt(TIOCSWINSZ), &size) == 0 else {
      throw failure("size the child terminal")
    }
    log.debug("terminal.configured")
    return handle
  }

  private static func capture(
    _ reader: Int32, until deadline: DispatchTime, output: inout Data, stopAtTitle: Bool
  ) throws {
    log.debug("terminal.capture_started")
    var descriptor = pollfd(fd: reader, events: Int16(POLLIN), revents: 0)
    var chunk = [UInt8](repeating: 0, count: chunkSize)
    while DispatchTime.now() < deadline {
      try Task.checkCancellation()
      _ = try InferenceProcess.checkMemory()
      let ready = poll(&descriptor, 1, interval)
      if ready == 0 || (ready < 0 && errno == EINTR) { continue }
      guard ready > 0 else { throw failure("poll the TUI") }
      let count = chunk.withUnsafeMutableBytes { Darwin.read(reader, $0.baseAddress, $0.count) }
      if count < 0, errno == EINTR { continue }
      if count == 0 || (count < 0 && errno == EIO) {
        guard !stopAtTitle else {
          throw InferenceFailure("The TUI exited before displaying ▌ lmd.")
        }
        return
      }
      guard count > 0 else { throw failure("read the TUI") }
      output.append(contentsOf: chunk.prefix(count))
      if stopAtTitle, output.contains(title) { return }
    }
    throw InferenceFailure("The TUI exceeded its 12-second PTY deadline.")
  }

  private static func failure(_ operation: String) -> InferenceFailure {
    InferenceFailure("Cannot \(operation). \(String(cString: strerror(errno)))")
  }
}
