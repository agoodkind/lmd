//
//  ShellExec.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ShellExec")

// MARK: - Shell exec helper

/// Run a command and capture its stdout as a UTF-8 string.
///
/// This public helper returns an empty string on failure. For system
/// readings, use the native sensor APIs in SwiftLMMonitor.
public func runCaptureStdout(_ path: String, arguments: [String]) -> String {
  let process = Process()
  process.executableURL = URL(fileURLWithPath: path)
  process.arguments = arguments
  let pipe = Pipe()
  process.standardOutput = pipe
  process.standardError = FileHandle.nullDevice
  let finished = DispatchSemaphore(value: 0)
  process.terminationHandler = { _ in finished.signal() }
  do {
    try process.run()
  } catch {
    log.error("sensor.launch_failed path=\(path, privacy: .public)")
    return ""
  }
  let data = pipe.fileHandleForReading.readDataToEndOfFile()
  finished.wait()
  guard process.terminationStatus == 0 else {
    log.error("sensor.command_failed status=\(process.terminationStatus, privacy: .public)")
    return ""
  }
  return String(data: data, encoding: .utf8) ?? ""
}
