//
//  ClusterPipe.swift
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

private let log = AppLogger.logger(category: "ClusterPipe")

// The coordinator queue owns both descriptors. Cancellation only updates the stop flag.
final class ClusterPipe: Sendable {
  private let input: FileHandle
  private let output: FileHandle
  private let now: @Sendable () -> ContinuousClock.Instant
  private let stopped = Mutex(false)

  init(
    input: FileHandle,
    output: FileHandle,
    now: @escaping @Sendable () -> ContinuousClock.Instant = { .now }
  ) {
    self.input = input
    self.output = output
    self.now = now
  }

  func configure() throws {
    for handle in [input, output] {
      let descriptor = handle.fileDescriptor
      let flags = fcntl(descriptor, F_GETFL, 0)
      guard flags >= 0, fcntl(descriptor, F_SETFL, flags | O_NONBLOCK) == 0 else {
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
      }
    }
    guard fcntl(output.fileDescriptor, F_SETNOSIGPIPE, 1) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
  }

  func cancel() {
    stopped.withLock { $0 = true }
  }

  func close() {
    for handle in [output, input] {
      do {
        try handle.close()
      } catch {
        log.error("cluster.pipe_close_failed")
      }
    }
  }

  func check() throws {
    if stopped.withLock({ $0 }) { throw CancellationError() }
  }

  private func check(_ deadline: ContinuousClock.Instant?) throws {
    try check()
    if let deadline, now() >= deadline {
      throw ClusterHostError("Cluster workers did not become ready in time.")
    }
  }

  private func wait(
    _ handle: FileHandle, event: Int16, deadline: ContinuousClock.Instant? = nil
  ) throws {
    let intervalMS: Int32 = 50
    var descriptor = pollfd(fd: handle.fileDescriptor, events: event, revents: 0)
    while true {
      try check(deadline)
      let count = Darwin.poll(&descriptor, 1, intervalMS)
      if count < 0, errno != EINTR {
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
      }
      if count <= 0 { continue }
      try check(deadline)
      guard descriptor.revents & event != 0 else {
        throw ClusterHostError("The cluster coordinator disconnected.")
      }
      return
    }
  }

  func write(_ line: Data) throws {
    try line.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
      guard let base = bytes.baseAddress else {
        throw ClusterHostError("Missing cluster batch.")
      }
      var sent = 0
      while sent < bytes.count {
        try wait(output, event: Int16(POLLOUT))
        let count = Darwin.write(output.fileDescriptor, base.advanced(by: sent), bytes.count - sent)
        if count > 0 {
          sent += count
        } else if count == 0 {
          throw POSIXError(.EIO)
        } else if errno != EAGAIN, errno != EINTR {
          throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
      }
    }
  }

  func readLine(deadline: ContinuousClock.Instant? = nil) throws -> Data {
    let capacity = 65_536
    let newline: UInt8 = 10
    var buffer = [UInt8](repeating: 0, count: capacity)
    var line = Data()
    while true {
      try wait(input, event: Int16(POLLIN), deadline: deadline)
      let count = Darwin.read(input.fileDescriptor, &buffer, capacity)
      if count < 0 {
        if errno == EINTR || errno == EAGAIN { continue }
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
      }
      guard count > 0 else { throw ClusterHostError("The cluster reply ended early.") }
      let end = buffer.prefix(count).firstIndex(of: newline) ?? count
      guard end <= ClusterLoadOptions.maximumLineBytes - line.count else {
        throw ClusterHostError("The cluster reply exceeds the host limit.")
      }
      line.append(contentsOf: buffer.prefix(end))
      if end < count {
        try check(deadline)
        guard end == count - 1, !line.isEmpty else {
          throw ClusterHostError("Expected one cluster reply.")
        }
        log.debug("cluster.reply_received bytes=\(line.count, privacy: .public)")
        return line
      }
    }
  }
}
