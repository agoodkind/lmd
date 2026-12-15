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
    var cancellationSignal: Int32?
    var closing = false
    var workerFailed = false
  }

  private let state = Mutex(State())
  private let exits = DispatchGroup()

  var cancellationSignal: Int32? { state.withLock { $0.cancellationSignal } }
  var cancelled: Bool { state.withLock { $0.cancellationSignal != nil || $0.workerFailed } }
  var workerPIDs: [Int32] { state.withLock { $0.workers.map(\.process.processIdentifier) } }

  private let persistent: Bool

  init(persistent: Bool = false) {
    self.persistent = persistent
  }

  func start(
    peer: String, sshArguments: [String]? = nil, hostfile: URL? = nil, rank: Int = 0
  ) throws -> ClusterChannel {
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
      if let hostfile {
        ClusterRing.configure(process, hostfile: hostfile, rank: rank)
      }
    }
    let monitor = persistent || hostfile != nil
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
      guard current.cancellationSignal == nil, !current.workerFailed else {
        throw CancellationError()
      }
      try exits.launchWorker(process) { [weak self] worker in
        // A failed rank can leave its neighbors blocked inside MLX.
        if monitor { self?.workerExited(status: worker.terminationStatus) }
      }
      current.workers.append(Worker(process: process, channel: channel))
    }
    log.info(
      "cluster.worker_started peer=\(peer, privacy: .public) pid=\(process.processIdentifier, privacy: .public)"
    )
    return channel
  }

  // Interrupt a blocked pipe read when a worker fails or the caller cancels.
  func cancel(signal: Int32 = SIGINT) {
    state.withLock { current in
      if current.cancellationSignal == nil { current.cancellationSignal = signal }
    }
    stopWorkers()
    log.info("cluster.workers_cancelled")
  }

  private func workerExited(status: Int32) {
    let failed = state.withLock { current in
      guard !current.closing, !current.workerFailed, current.cancellationSignal == nil,
        persistent || status != 0
      else { return false }
      current.workerFailed = true
      return true
    }
    if failed {
      log.error("cluster.worker_exited status=\(status, privacy: .public)")
      stopWorkers()
    }
  }

  func stopUnconnectedRing() {
    log.error("cluster.ring_connection_timeout")
    stopWorkers()
  }

  private func stopWorkers() {
    state.withLock { current in
      for worker in current.workers where worker.process.isRunning {
        worker.process.terminate()
      }
    }
  }

  func waitForExit() {
    exits.wait()
  }

  func close() throws {
    let workers = state.withLock { current in
      current.closing = true
      return current.workers
    }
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

// MARK: - DispatchGroup

extension DispatchGroup {
  /// A worker can exit before the launch call returns.
  func launchWorker(_ process: Process, onExit: @escaping @Sendable (Process) -> Void) throws {
    enter()
    process.terminationHandler = { [self] worker in
      defer { leave() }
      onExit(worker)
    }
    do {
      try process.run()
    } catch {
      process.terminationHandler = nil
      leave()
      log.error("cluster.worker_launch_failed error=\(String(describing: error), privacy: .public)")
      throw error
    }
  }
}
