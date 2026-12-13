//
//  ClusterWorkerPool.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Darwin
import Foundation
import Synchronization

private let log = AppLogger.logger(category: "ClusterWorkerPool")

final class ClusterWorkerPool: Sendable {
  private struct Worker {
    let process: Process
    let channel: ClusterChannel
  }

  private struct State {
    var workers: [Worker] = []
    var cancelled = false
  }

  private let state = Mutex(State())

  var cancelled: Bool { state.withLock { $0.cancelled } }

  func start(peer: String, sshArguments: [String]? = nil) throws -> ClusterChannel {
    let process = Process()
    if let sshArguments {
      process.executableURL = URL(fileURLWithPath: "/usr/bin/ssh")
      process.arguments = sshArguments
    } else {
      guard let executable = Bundle.main.executableURL else {
        throw ValidationError("Cannot locate the lmd executable.")
      }
      process.executableURL = executable
      process.arguments = ["cluster", "worker"]
    }
    let input = Pipe()
    let output = Pipe()
    process.standardInput = input
    process.standardOutput = output
    let channel = ClusterChannel(
      input: output.fileHandleForReading, output: input.fileHandleForWriting)
    // A disconnected SSH process must report a write error without killing the coordinator.
    guard fcntl(channel.output.fileDescriptor, F_SETNOSIGPIPE, 1) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    try state.withLock { current in
      guard !current.cancelled else { throw CancellationError() }
      try process.run()
      current.workers.append(Worker(process: process, channel: channel))
    }
    log.info(
      "cluster.worker_started peer=\(peer, privacy: .public) pid=\(process.processIdentifier, privacy: .public)"
    )
    return channel
  }

  // Interrupt a blocked pipe read when a worker fails or the caller cancels.
  func cancel() {
    state.withLock { current in
      current.cancelled = true
      for worker in current.workers where worker.process.isRunning {
        worker.process.terminate()
      }
    }
    log.info("cluster.workers_cancelled")
  }

  func waitForExit() {
    let workers = state.withLock { $0.workers }
    for worker in workers { worker.process.waitUntilExit() }
  }

  func close() throws {
    let workers = state.withLock { $0.workers }
    for worker in workers {
      do {
        try worker.channel.output.close()
      } catch {
        log.error("cluster.close_failed")
        cancel()
      }
    }
    waitForExit()
    if cancelled { throw CancellationError() }
    guard workers.allSatisfy({ $0.process.terminationStatus == 0 }) else {
      throw ValidationError("A cluster worker exited with an error.")
    }
    log.info("cluster.workers_closed")
  }
}
