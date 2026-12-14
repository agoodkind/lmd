//
//  ClusterBatchOutput.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "ClusterBatchOutput")

struct ClusterBatchOutput {
  private let pool: ClusterWorkerPool

  static func write(_ data: Data, pool: ClusterWorkerPool) throws {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("ClusterBatchOutput", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterBatchOutput", interval) }

    let output = Self(pool: pool)
    try output.checkCancellation()
    var info = stat()
    guard fstat(STDOUT_FILENO, &info) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    let kind = info.st_mode & S_IFMT
    if kind == S_IFIFO || kind == S_IFSOCK {
      // The coordinator handles a closed pipe as a write error and stops its workers.
      try withFlag(F_GETNOSIGPIPE, F_SETNOSIGPIPE, 1) {
        try output.writeNonblocking(data)
      }
    } else if kind == S_IFREG {
      try output.writeChunks(data)
    } else {
      try output.writeNonblocking(data)
    }
    log.debug("cluster.output_written bytes=\(data.count, privacy: .public)")
  }

  private static func control(_ command: Int32, _ argument: Int32) throws -> Int32 {
    while true {
      let result = fcntl(STDOUT_FILENO, command, argument)
      if result >= 0 { return result }
      if errno != EINTR { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
    }
  }

  private static func withFlag(
    _ get: Int32, _ set: Int32, _ flag: Int32, perform: () throws -> Void
  ) throws {
    let original = try control(get, 0)
    if original & flag != 0 {
      try perform()
      return
    }
    _ = try control(set, original | flag)
    let result = Result { try perform() }
    do {
      _ = try control(set, original)
    } catch {
      if case .success = result { throw error }
      log.error("cluster.output_restore_failed command=\(set, privacy: .public)")
    }
    try result.get()
  }

  private func checkCancellation() throws {
    try Task.checkCancellation()
    if pool.cancelled { throw CancellationError() }
  }

  private func writeNonblocking(_ data: Data) throws {
    try Self.withFlag(F_GETFL, F_SETFL, O_NONBLOCK) { try writeChunks(data) }
  }

  private func writeChunks(_ data: Data) throws {
    let chunkSize = 65_536
    try data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
      guard let base = bytes.baseAddress else { return }
      var offset = 0
      while offset < bytes.count {
        try checkCancellation()
        let length = min(chunkSize, bytes.count - offset)
        let count = Darwin.write(STDOUT_FILENO, base.advanced(by: offset), length)
        if count > 0 {
          offset += count
        } else if count == 0 {
          throw POSIXError(.EIO)
        } else if errno == EAGAIN {
          try waitForReader()
        } else if errno != EINTR {
          throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
      }
    }
  }

  private func waitForReader() throws {
    // Return to the cancellation check even if the reader leaves its pipe open and idle.
    let cancellationIntervalMS: Int32 = 50
    var output = pollfd(fd: STDOUT_FILENO, events: Int16(POLLOUT), revents: 0)
    let ready = Darwin.poll(&output, 1, cancellationIntervalMS)
    if ready < 0, errno != EINTR {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    try checkCancellation()
    if ready > 0, output.revents & Int16(POLLOUT) == 0 { throw POSIXError(.EPIPE) }
  }
}
