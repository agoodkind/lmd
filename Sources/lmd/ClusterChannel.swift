//
//  ClusterChannel.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Darwin
import Foundation
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterChannel")

// Both ends prefix every message with its encoded byte count. The same process
// handles the prompt and each subsequent token until the coordinator closes stdin.
struct ClusterChannel {
  let input: FileHandle
  let output: FileHandle

  struct Coding {
    let bytes: Int
    let elapsedMS: Double
  }

  @discardableResult
  func send(_ message: some Encodable) throws -> Coding {
    let start = ContinuousClock.now
    let data = try JSONEncoder().encode(message)
    let elapsed = (ContinuousClock.now - start) / .milliseconds(1)
    try sendFrame(data)
    return Coding(bytes: data.count, elapsedMS: elapsed)
  }

  func sendStep(_ step: some Encodable, command: ClusterWorker.Command?) throws -> Coding {
    let header = try command.map { try send($0) }
    let body = try send(step)
    return Coding(
      bytes: (header?.bytes ?? 0) + body.bytes,
      elapsedMS: (header?.elapsedMS ?? 0) + body.elapsedMS)
  }

  func transfer(sent: Coding, received: Coding) throws -> ClusterTransport.Transfer {
    guard let worker = try receive(ClusterWorker.CodingTimes.self) else {
      throw ValidationError("The cluster worker did not return JSON timings.")
    }
    return ClusterTransport.Transfer(
      sentBytes: sent.bytes,
      receivedBytes: received.bytes,
      encodingMS: sent.elapsedMS + worker.encodingMS,
      decodingMS: received.elapsedMS + worker.decodingMS)
  }

  func sendFrame(_ data: Data) throws {
    let prefix = try ClusterFrame.prefix(for: data.count)
    try output.write(contentsOf: prefix)
    try output.write(contentsOf: data)
    log.debug("cluster.frame_sent bytes=\(data.count, privacy: .public)")
  }

  func receive<Value: Decodable>(_ type: Value.Type) throws -> Value? {
    try receiveTimed(type)?.value
  }

  func receiveTimed<Value: Decodable>(_ type: Value.Type) throws -> (value: Value, coding: Coding)?
  {
    guard let data = try receiveFrame() else { return nil }
    let start = ContinuousClock.now
    let value = try JSONDecoder().decode(type, from: data)
    let elapsed = (ContinuousClock.now - start) / .milliseconds(1)
    return (value, Coding(bytes: data.count, elapsedMS: elapsed))
  }

  private func receiveFrame(expected: Int? = nil) throws -> Data? {
    guard let prefix = try read(ClusterFrame.prefixSize) else { return nil }
    let length = try ClusterFrame.length(from: prefix)
    if let expected, length != expected {
      throw ValidationError("The cluster frame length did not match the requested size.")
    }
    guard let data = try read(length) else {
      throw ValidationError("The worker sent an invalid frame length or an empty frame.")
    }
    return data
  }

  func receiveTensor(bytes: Int) throws -> Data {
    guard let data = try receiveFrame(expected: bytes) else {
      throw ValidationError("The worker did not return a complete attention cache.")
    }
    return data
  }

  func measure(path: ClusterTransport.Path) throws -> ClusterTransport {
    var payload = Data(count: ClusterTransport.probeBytes)
    try payload.withUnsafeMutableBytes { bytes in
      guard let buffer = bytes.baseAddress else {
        throw ValidationError("Cannot allocate the cluster probe.")
      }
      arc4random_buf(buffer, bytes.count)
    }
    let origin = ContinuousClock.now
    return try ClusterTransport(
      path: path,
      payload: payload,
      now: { ContinuousClock.now - origin },
      exchange: { data in
        try sendFrame(data)
        guard let echo = try receiveFrame(expected: data.count) else {
          throw ValidationError("The worker disconnected during a cluster probe.")
        }
        return echo
      }
    )
  }

  func echoProbes() throws {
    for size in ClusterTransport.probeSizes {
      guard let data = try receiveFrame(expected: size) else {
        throw ValidationError("Missing cluster probe.")
      }
      try sendFrame(data)
    }
  }

  private func read(_ count: Int) throws -> Data? {
    let chunkSize = 65_536
    var data = Data()
    while data.count < count {
      try Task.checkCancellation()
      guard let bytes = try input.read(upToCount: min(chunkSize, count - data.count)),
        !bytes.isEmpty
      else {
        if data.isEmpty { return nil }
        throw ValidationError("The worker closed the connection during a frame.")
      }
      data.append(bytes)
    }
    return data
  }
}
