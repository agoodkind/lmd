//
//  ClusterRing.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Darwin
import Foundation
import MLX
import Synchronization

private let log = AppLogger.logger(category: "ClusterRing")

struct ClusterRing: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "ring",
    abstract: "Verify MLX allSum across three local TCP Ring processes.",
    discussion: """
      Each process checks five sums of 4,096 Int32 elements on the CPU.
      JSON reports the time in nanoseconds for each call through evaluation.
      The first sample includes initial setup after the group connects.
      """
  )

  @Option(name: .customLong("rank"), help: .hidden) var localRank: Int?

  private static let rankCount = 3
  private static let sampleCount = 5
  private static let elementCount = 4_096
  private static let loopback = "127.0.0.1"
  private static let timeoutSeconds = 30

  private struct Measurement: Codable {
    let rank: Int
    let allSumNanoseconds: [UInt64]
  }

  func run() throws {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("ClusterRing", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterRing", interval) }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    var output: Data
    if let localRank {
      output = try Device.withDefaultDevice(.cpu) {
        try withError { try encoder.encode(Self.measure(rank: localRank)) }
      }
    } else {
      output = try encoder.encode(Self.launch())
    }
    output.append(contentsOf: "\n".utf8)
    try FileHandle.standardOutput.write(contentsOf: output)
  }

  private static func measure(rank: Int) throws -> Measurement {
    let group = try join(rank: rank, size: rankCount)
    let timings = try (0..<sampleCount).map { sample in
      let input = MLXArray((0..<elementCount).map { Int32($0 + sample + rank) })
      let start = DispatchTime.now().uptimeNanoseconds
      let sum = try withError {
        let result = MLXDistributed.allSum(input, group: group, stream: .cpu)
        eval(result)
        return result
      }
      let elapsed = DispatchTime.now().uptimeNanoseconds - start
      let values = sum.asArray(Int32.self)
      let rankSum = (0..<rankCount).reduce(0, +)
      guard values.count == elementCount,
        values.indices.allSatisfy({ values[$0] == Int32(($0 + sample) * rankCount + rankSum) })
      else { throw ValidationError("Rank \(rank) received an incorrect sum for sample \(sample).") }
      return elapsed
    }
    log.info("cluster.ring_verified rank=\(rank, privacy: .public)")
    return Measurement(rank: rank, allSumNanoseconds: timings)
  }

  static func join(rank: Int, size: Int) throws -> MLXDistributed.Group {
    let environment = ProcessInfo.processInfo.environment
    guard size > 1, (0..<size).contains(rank), environment["MLX_RANK"] == String(rank),
      let path = environment["MLX_HOSTFILE"]
    else { throw ValidationError("Start local workers with lmd cluster.") }
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    let hosts = try JSONDecoder().decode([[String]].self, from: data)
    guard hosts.count == size, hosts.allSatisfy(isLoopback) else {
      throw ValidationError("Each rank requires one local TCP port.")
    }
    let group = try MLXDistributed.initialize(backend: .ring, strict: true)
    guard try group.rank == rank, try group.size == size else {
      throw ValidationError("Rank \(rank) joined the wrong MLX group.")
    }
    return group
  }

  private static func isLoopback(_ hosts: [String]) -> Bool {
    guard hosts.count == 1, let host = hosts.first,
      let port = UInt16(host.dropFirst(loopback.count + 1)), port > 0
    else { return false }
    return host == "\(loopback):\(port)"
  }

  private static func launch() throws -> [Measurement] {
    guard let executable = Bundle.main.executableURL else {
      throw ValidationError("Cannot locate the lmd executable.")
    }
    return try withHostfile(size: rankCount) { hostfile in
      try runWorkers(executable: executable, hostfile: hostfile)
    }
  }

  static func withHostfile<Result>(size: Int, run: (URL) throws -> Result) throws -> Result {
    guard size > 1 else { throw ValidationError("Provide at least two local peers for TCP Ring.") }
    let hostfile = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try JSONEncoder().encode(localHosts(size: size)).write(
      to: hostfile, options: .withoutOverwriting)
    defer {
      do {
        try FileManager.default.removeItem(at: hostfile)
      } catch {
        log.error(
          "cluster.hostfile_cleanup_failed error=\(error.localizedDescription, privacy: .public)")
      }
    }
    return try run(hostfile)
  }

  static func configure(_ process: Process, hostfile: URL, rank: Int) {
    var environment = ProcessInfo.processInfo.environment
    environment["MLX_HOSTFILE"] = hostfile.path
    environment["MLX_RANK"] = String(rank)
    environment["MLX_RING_SOURCE_IPS"] = loopback
    environment["MLX_RING_VERBOSE"] = nil
    process.environment = environment
  }

  private final class Completion: Sendable {
    let finished = DispatchSemaphore(value: 0)
    let interruption = Mutex<Int32?>(nil)
  }

  private static func runWorkers(executable: URL, hostfile: URL) throws -> [Measurement] {
    log.info("cluster.ring_starting ranks=\(rankCount, privacy: .public)")
    let completion = Completion()
    let sources = [SIGINT, SIGTERM].map { number in
      let previous = signal(number, SIG_IGN)
      let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
      source.setEventHandler {
        completion.interruption.withLock { $0 = number }
        completion.finished.signal()
      }
      source.resume()
      return (source, previous)
    }
    defer {
      for (source, previous) in sources {
        source.cancel()
        signal(Int32(source.handle), previous)
      }
    }

    var workers: [Process] = []
    var outputs: [Pipe] = []
    defer {
      for worker in workers where worker.isRunning {
        kill(worker.processIdentifier, SIGKILL)
      }
      for worker in workers { worker.waitUntilExit() }
    }
    let deadline = DispatchTime.now() + .seconds(timeoutSeconds)
    for rank in 0..<rankCount {
      let process = Process()
      process.executableURL = executable
      process.arguments = ["cluster", "ring", "--rank", String(rank)]
      configure(process, hostfile: hostfile, rank: rank)
      let output = Pipe()
      process.standardOutput = output
      process.terminationHandler = { _ in completion.finished.signal() }
      try process.run()
      workers.append(process)
      outputs.append(output)
    }

    try wait(workers, completion: completion, deadline: deadline)
    return try outputs.enumerated().map { rank, output in
      let data = output.fileHandleForReading.readDataToEndOfFile()
      let result = try JSONDecoder().decode(Measurement.self, from: data)
      guard result.rank == rank, result.allSumNanoseconds.count == sampleCount else {
        throw ValidationError("Rank \(rank) did not report all samples.")
      }
      return result
    }
  }

  private static func wait(_ workers: [Process], completion: Completion, deadline: DispatchTime)
    throws
  {
    for _ in workers {
      guard completion.finished.wait(timeout: deadline) == .success else {
        throw ValidationError("The local MLX ring exceeded \(timeoutSeconds) seconds.")
      }
      if let number = completion.interruption.withLock({ $0 }) {
        let signalExitBase: Int32 = 128
        throw ExitCode(signalExitBase + number)
      }
      for (rank, worker) in workers.enumerated()
      where !worker.isRunning && worker.terminationStatus != 0 {
        throw ValidationError("Local MLX ring rank \(rank) failed.")
      }
    }
  }

  private static func localHosts(size: Int) throws -> [[String]] {
    // Keep every socket open until the kernel assigns distinct ports to all ranks.
    var sockets: [Int32] = []
    defer {
      for descriptor in sockets { Darwin.close(descriptor) }
    }
    return try (0..<size).map { _ in
      let descriptor = socket(AF_INET, SOCK_STREAM, 0)
      guard descriptor >= 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
      sockets.append(descriptor)
      var address = sockaddr_in()
      var length = socklen_t(MemoryLayout<sockaddr_in>.size)
      address.sin_len = UInt8(length)
      address.sin_family = sa_family_t(AF_INET)
      address.sin_addr.s_addr = inet_addr(loopback)
      try withUnsafeMutablePointer(to: &address) { pointer in
        try pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { endpoint in
          guard Darwin.bind(descriptor, endpoint, length) == 0,
            getsockname(descriptor, endpoint, &length) == 0
          else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
        }
      }
      return ["\(loopback):\(UInt16(bigEndian: address.sin_port))"]
    }
  }
}
