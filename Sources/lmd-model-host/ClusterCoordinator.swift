//
//  ClusterCoordinator.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import SwiftLMCore
import Synchronization

private let log = AppLogger.logger(category: "ClusterCoordinator")
private let signposter = AppLogger.signposter(category: "Performance")

final class ClusterCoordinator: ClusterConnection {
  private let model: String
  private let options: ClusterLoadOptions
  private let contextLength: Int?
  private let process = Process()
  private let commands = Pipe()
  private let replies = Pipe()
  private let channel: ClusterPipe
  private let queue = DispatchQueue(label: "io.goodkind.lmd.cluster.coordinator")
  private let exited = DispatchGroup()
  private let workers = Mutex<[Worker]>([])
  private let closed = Mutex(false)

  init(model: String, options: ClusterLoadOptions, contextLength: Int?) {
    self.model = model
    self.options = options
    self.contextLength = contextLength
    channel = ClusterPipe(
      input: replies.fileHandleForReading, output: commands.fileHandleForWriting)
  }

  func arguments(plan: URL) -> [String] {
    var arguments = [
      "cluster", "infer", plan.path, "--model", model, "--batch", "--cluster-host",
      "--max-tokens", String(options.maxTokens),
    ]
    if let contextLength { arguments += ["--cluster-context-length", String(contextLength)] }
    if options.cpu { arguments.append("--cpu") }
    if options.ring { arguments.append("--ring") }
    for peer in options.ssh { arguments += ["--ssh", peer] }
    if let config = options.sshConfig { arguments += ["--ssh-config", config] }
    if let executable = options.sshExecutable { arguments += ["--ssh-executable", executable] }
    for assignment in options.peerModel { arguments += ["--peer-model", assignment] }
    for token in options.stopToken { arguments += ["--stop-token", String(token)] }
    return arguments
  }

  func start(onExit: @escaping @Sendable () -> Void) async throws -> ClusterReady {
    try await perform { [self] in
      let interval = signposter.beginInterval("cluster.load", id: signposter.makeSignpostID())
      defer { signposter.endInterval("cluster.load", interval) }
      let manager = FileManager.default
      let directory = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
      try manager.createDirectory(
        at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
      defer {
        do {
          try manager.removeItem(at: directory)
        } catch {
          log.error("cluster.inventory_cleanup_failed")
        }
      }
      let plan = directory.appendingPathComponent("plan.json")
      try options.plan.write(to: plan, options: .atomic)
      try launch(plan: plan, onExit: onExit)
      let readinessSeconds = 300
      let line = try channel.readLine(deadline: ContinuousClock.now + .seconds(readinessSeconds))
      let ready = try JSONDecoder().decode(ClusterReady.self, from: line)
      let identities = ready.workerPIDs.compactMap { Worker($0, parent: process.processIdentifier) }
      guard !identities.isEmpty, identities.count == ready.workerPIDs.count,
        Set(ready.workerPIDs).count == identities.count, process.isRunning
      else { throw ClusterHostError("The coordinator did not report live cluster workers.") }
      workers.withLock { $0 = identities }
      return ready
    }
  }

  private func launch(plan: URL, onExit: @escaping @Sendable () -> Void) throws {
    guard let host = Bundle.main.executableURL else {
      throw ClusterHostError("Cannot locate the model host executable.")
    }
    let directory = host.deletingLastPathComponent()
    process.executableURL = directory.appendingPathComponent("lmd")
    process.currentDirectoryURL = directory
    process.arguments = arguments(plan: plan)
    process.standardInput = commands
    process.standardOutput = replies
    process.standardError = FileHandle.standardError
    try channel.check()
    exited.enter()
    process.terminationHandler = { [exited] _ in
      exited.leave()
      onExit()
    }
    do {
      try process.run()
    } catch {
      exited.leave()
      throw error
    }
    log.info("cluster.coordinator_started pid=\(self.process.processIdentifier, privacy: .public)")
    try channel.configure()
  }

  func exchange(_ line: Data) async throws -> Data {
    try await perform { [self] in
      let interval = signposter.beginInterval("cluster.request", id: signposter.makeSignpostID())
      defer { signposter.endInterval("cluster.request", interval) }
      try channel.write(line)
      return try channel.readLine()
    }
  }

  private func perform<Value: Sendable>(
    _ operation: @escaping @Sendable () throws -> Value
  ) async throws -> Value {
    try await withTaskCancellationHandler {
      try Task.checkCancellation()
      return try await withCheckedThrowingContinuation { continuation in
        queue.async { [channel] in
          continuation.resume(
            with: Result {
              try channel.check()
              return try operation()
            })
        }
      }
    } onCancel: {
      channel.cancel()
    }
  }

  func residentBytes() throws -> Int64 {
    guard process.isRunning else { throw ClusterHostError("The cluster coordinator exited.") }
    let coordinator = process.processIdentifier
    var total = try HostMemory.childProcessRSS(processID: coordinator)
    for worker in workers.withLock({ $0 }) {
      guard worker.isCurrent(parent: coordinator) else {
        throw ClusterHostError("A cluster worker exited.")
      }
      total += try HostMemory.childProcessRSS(processID: worker.pid)
    }
    return total
  }

  func shutdown() async {
    channel.cancel()
    // Serialize cleanup after the pending read or write, even if its caller was cancelled.
    await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
      queue.async { [self] in
        stop()
        continuation.resume()
      }
    }
  }

  private func stop() {
    let shouldStop = closed.withLock { state in
      if state { return false }
      state = true
      return true
    }
    guard shouldStop else { return }
    let interval = signposter.beginInterval("cluster.stop", id: signposter.makeSignpostID())
    defer { signposter.endInterval("cluster.stop", interval) }
    var ranks = workers.withLock { $0 }
    if process.isRunning {
      if ranks.isEmpty { ranks = Worker.children(of: process.processIdentifier) }
      process.terminate()
    }
    channel.close()
    // The broker allows five seconds for model-host shutdown.
    let graceSeconds = 2
    if exited.wait(timeout: .now() + .seconds(graceSeconds)) == .timedOut {
      log.error("cluster.coordinator_timeout")
      if process.isRunning {
        if ranks.isEmpty { ranks = Worker.children(of: process.processIdentifier) }
        kill(process.processIdentifier, SIGKILL)
      }
    }
    for worker in ranks where worker.isCurrent() {
      kill(worker.pid, SIGKILL)
    }
    if exited.wait(timeout: .now() + .seconds(1)) == .timedOut {
      log.error("cluster.coordinator_reap_failed")
    }
    log.info("cluster.coordinator_stopped")
  }
}

// MARK: - ClusterCoordinator

extension ClusterCoordinator {
  // Verify the original worker's start time before sampling or stopping a reused PID.
  private struct Worker: Sendable {
    let pid: pid_t
    let seconds: UInt64
    let microseconds: UInt64

    init?(_ pid: pid_t, parent: pid_t? = nil) {
      guard pid > 0 else { return nil }
      var info = proc_bsdinfo()
      let size = Int32(MemoryLayout<proc_bsdinfo>.size)
      guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
        parent == nil || parent == pid_t(info.pbi_ppid)
      else { return nil }
      self.pid = pid
      seconds = info.pbi_start_tvsec
      microseconds = info.pbi_start_tvusec
    }

    func isCurrent(parent: pid_t? = nil) -> Bool {
      guard let current = Worker(pid, parent: parent) else { return false }
      return seconds == current.seconds && microseconds == current.microseconds
    }

    // A stalled rank may require termination before the readiness message arrives.
    static func children(of parent: pid_t) -> [Self] {
      let count = proc_listchildpids(parent, nil, 0)
      guard count > 0 else { return [] }
      var pids = [pid_t](repeating: 0, count: Int(count))
      let size = Int32(pids.count * MemoryLayout<pid_t>.stride)
      guard proc_listchildpids(parent, &pids, size) > 0 else { return [] }
      return pids.compactMap { Worker($0, parent: parent) }
    }
  }
}
