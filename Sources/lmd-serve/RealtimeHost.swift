//
//  RealtimeHost.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import LMDServeSupport
import Synchronization

private let log = AppLogger.logger(category: "RealtimeHost")
private let signposter = AppLogger.signposter(category: "Performance")

func withRealtimeHost<Value: Sendable>(
  _ operation: @escaping @Sendable (RealtimePipe) async throws -> Value
) async throws -> Value {
  let interval = signposter.beginInterval("realtime.session", id: signposter.makeSignpostID())
  defer { signposter.endInterval("realtime.session", interval) }
  try Task.checkCancellation()
  let host = RealtimeHost()
  try await host.start()
  return try await withTaskCancellationHandler {
    let value: Value
    do {
      try Task.checkCancellation()
      value = try await operation(host.pipe)
    } catch {
      log.notice(
        "realtime.session_interrupted kind=\(String(reflecting: type(of: error)), privacy: .public)"
      )
      host.terminate()
      await host.finish()
      throw error
    }
    await host.finish()
    try Task.checkCancellation()
    try host.checkExit()
    return value
  } onCancel: {
    host.terminate()
  }
}

private final class RealtimeHost: Sendable {
  private let process = Process()
  private let commands = Pipe()
  private let events = Pipe()
  private let terminated = DispatchGroup()
  private let stopping = Mutex(false)

  var pipe: RealtimePipe {
    RealtimePipe(input: events.fileHandleForReading, output: commands.fileHandleForWriting)
  }

  func start() async throws {
    let path = resolveSiblingBinaryPath("lmd-model-host")
    process.executableURL = URL(fileURLWithPath: path)
    process.arguments = [RealtimeSpeech.hostArgument]
    process.standardInput = commands
    process.standardOutput = events
    terminated.enter()
    process.terminationHandler = { [terminated] child in
      log.info(
        "realtime.host_exited pid=\(child.processIdentifier, privacy: .public) status=\(child.terminationStatus, privacy: .public)"
      )
      terminated.leave()
    }
    try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
      DispatchQueue.global().async { [process, terminated] in
        do {
          try process.run()
          log.info("realtime.host_spawned pid=\(process.processIdentifier, privacy: .public)")
          continuation.resume()
        } catch {
          log.error(
            "realtime.spawn_failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
          terminated.leave()
          continuation.resume(throwing: error)
        }
      }
    }
  }

  func terminate() {
    stopping.withLock { requested in
      guard !requested, process.isRunning else { return }
      requested = true
      process.terminate()
      log.info("realtime.host_stopping pid=\(self.process.processIdentifier, privacy: .public)")
    }
  }

  func finish() async {
    for handle in [commands.fileHandleForWriting, events.fileHandleForReading] {
      do {
        try handle.close()
      } catch {
        log.error("realtime.pipe_close_failed")
      }
    }
    // A cancelled request must still reap its child before releasing the speech session.
    await withCheckedContinuation { continuation in
      terminated.notify(queue: .global()) { continuation.resume() }
    }
  }

  func checkExit() throws {
    let status = process.terminationStatus
    if process.terminationReason == .exit, status == EXIT_SUCCESS { return }
    throw MediaRecognition.Failure.unavailable(
      "The realtime transcription host exited unexpectedly.")
  }
}
