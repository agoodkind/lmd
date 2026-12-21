//
//  ClusterBatchInput.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Darwin
import Foundation
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterBatchInput")

struct ClusterBatchInput {
  private let pool: ClusterWorkerPool
  private let decoder = JSONDecoder()
  private var line = Data()
  private var lineNumber = 1

  static func read(pool: ClusterWorkerPool, consume: ([[Int32]]) throws -> Void) throws {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("ClusterBatchInput", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterBatchInput", interval) }

    var input = Self(pool: pool)
    let chunkSize = 65_536
    var buffer = [UInt8](repeating: 0, count: chunkSize)
    while true {
      let count = try input.readChunk(into: &buffer)
      try input.checkCancellation()
      if count == 0 {
        if !input.line.isEmpty { try input.submit(consume) }
        return
      }
      try input.accept(buffer.prefix(count), consume: consume)
    }
  }

  private func checkCancellation() throws {
    try Task.checkCancellation()
    if pool.cancelled { throw CancellationError() }
  }

  private func readChunk(into buffer: inout [UInt8]) throws -> Int {
    // A worker shutdown does not close the coordinator's stdin. Bound the wait between checks.
    let cancellationIntervalMS: Int32 = 50
    let capacity = buffer.count
    var input = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
    while true {
      try checkCancellation()
      let ready = Darwin.poll(&input, 1, cancellationIntervalMS)
      if ready < 0 {
        if errno == EINTR { continue }
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
      }
      if ready == 0 { continue }
      // A pipe can still contain the last line after its writer closes.
      guard input.revents & Int16(POLLIN | POLLHUP) != 0 else {
        throw ValidationError("Cannot read cluster batches from standard input.")
      }
      let count = Darwin.read(STDIN_FILENO, &buffer, capacity)
      if count >= 0 { return count }
      if errno == EINTR || errno == EAGAIN { continue }
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
  }

  private mutating func accept(
    _ bytes: ArraySlice<UInt8>, consume: ([[Int32]]) throws -> Void
  ) throws {
    let newline: UInt8 = 10
    var remaining = bytes
    while !remaining.isEmpty {
      let end = remaining.firstIndex(of: newline) ?? remaining.endIndex
      if end > remaining.startIndex {
        let part = remaining[..<end]
        _ = try ClusterFrame.prefix(for: line.count + part.count)
        // JSONDecoder also accepts UTF-16 and UTF-32. Their array delimiters contain zero bytes.
        guard !part.contains(0) else {
          throw ValidationError("Encode cluster batch \(lineNumber) as UTF-8 JSON.")
        }
        line.append(contentsOf: part)
      }
      if end == remaining.endIndex { return }
      try submit(consume)
      remaining = remaining[(end + 1)...]
    }
  }

  private mutating func submit(_ consume: ([[Int32]]) throws -> Void) throws {
    try checkCancellation()
    let batch: [[Int32]]
    do {
      batch = try decoder.decode([[Int32]].self, from: line)
    } catch {
      throw ValidationError("Provide a JSON array of token ID arrays on line \(lineNumber).")
    }
    guard !batch.isEmpty else {
      throw ValidationError("Provide at least one prompt on line \(lineNumber).")
    }
    for prompt in batch {
      guard !prompt.isEmpty, prompt.allSatisfy({ $0 >= 0 }) else {
        throw ValidationError("Each prompt on line \(lineNumber) needs nonnegative token IDs.")
      }
    }
    line = Data()
    try checkCancellation()
    log.debug("cluster.batch_read prompts=\(batch.count, privacy: .public)")
    try consume(batch)
    lineNumber += 1
  }
}
