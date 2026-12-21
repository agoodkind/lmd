//
//  RealtimePipe.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import SwiftLMRuntime
import Synchronization

private let log = AppLogger.logger(category: "RealtimePipe")
private let signposter = AppLogger.signposter(category: "Performance")

/// One reader and one writer can operate concurrently. The caller owns both handles.
/// End the session after cancellation or failure because a frame may be incomplete.
public struct RealtimePipe: Sendable {
  enum Failure: Error, Equatable {
    case invalidLength
    case truncated
    case invalidFormat
  }

  public static let frameLimit = 1_048_576
  private let input: FileHandle
  private let output: FileHandle

  public init(input: FileHandle, output: FileHandle) {
    self.input = input
    self.output = output
  }

  /// Only a clean end of input between frames returns nil.
  public func read<Value: Decodable & Sendable>(
    _ type: Value.Type, limit: Int = Self.frameLimit
  ) async throws -> Value? {
    try await read(type, limit: limit, onRead: nil)
  }

  func read<Value: Decodable & Sendable>(
    _ type: Value.Type, limit: Int = Self.frameLimit, onRead: (@Sendable () -> Void)?
  ) async throws -> Value? {
    let interval = signposter.beginInterval("realtime.read", id: signposter.makeSignpostID())
    defer { signposter.endInterval("realtime.read", interval) }
    return try await Self.withChannel(input) { channel in
      let prefix = try await Self.receive(ClusterFrame.prefixSize, from: channel, onRead: onRead)
      if prefix.isEmpty { return nil }
      guard prefix.count == ClusterFrame.prefixSize else { throw Failure.truncated }
      let length: Int
      do {
        length = try ClusterFrame.length(from: prefix)
      } catch {
        throw Failure.invalidLength
      }
      guard length <= limit else { throw Failure.invalidLength }
      let data = try await Self.receive(length, from: channel)
      guard data.count == length else { throw Failure.truncated }
      var format = PropertyListDecoder.PropertyListFormat.binary
      let value = try PropertyListDecoder().decode(type, from: data, format: &format)
      guard format == .binary else { throw Failure.invalidFormat }
      log.debug("realtime.frame_read bytes=\(length, privacy: .public)")
      return value
    }
  }

  public func write<Value: Encodable & Sendable>(
    _ value: Value, limit: Int = Self.frameLimit
  ) async throws {
    let interval = signposter.beginInterval("realtime.write", id: signposter.makeSignpostID())
    defer { signposter.endInterval("realtime.write", interval) }
    try Task.checkCancellation()
    let encoder = PropertyListEncoder()
    encoder.outputFormat = .binary
    let payload = try encoder.encode(value)
    guard payload.count <= limit else { throw Failure.invalidLength }
    let frame = try ClusterFrame.prefix(for: payload.count) + payload
    let bytes = frame.withUnsafeBytes { DispatchData(bytes: $0) }
    guard fcntl(output.fileDescriptor, F_SETNOSIGPIPE, 1) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    try await Self.withChannel(output) { channel in
      let _: Void = try await withCheckedThrowingContinuation { continuation in
        channel.write(offset: 0, data: bytes, queue: .global()) { done, _, error in
          guard done else { return }
          if error == 0 {
            continuation.resume()
          } else {
            continuation.resume(throwing: NSError(domain: NSPOSIXErrorDomain, code: Int(error)))
          }
        }
      }
    }
    log.debug("realtime.frame_written bytes=\(payload.count, privacy: .public)")
  }

  private static func receive(
    _ length: Int, from channel: DispatchIO, onRead: (@Sendable () -> Void)? = nil
  ) async throws -> Data {
    let buffer = Mutex(Data())
    try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
      channel.read(offset: 0, length: length, queue: .global()) { done, data, error in
        if let data { buffer.withLock { $0.append(Data(data)) } }
        guard done else { return }
        if error == 0 {
          continuation.resume()
        } else {
          continuation.resume(throwing: NSError(domain: NSPOSIXErrorDomain, code: Int(error)))
        }
      }
      onRead?()
    }
    return buffer.withLock { $0 }
  }

  // DispatchIO controls the descriptor until its cleanup handler runs. Wait for that
  // callback even on cancellation before the caller can close or reuse the handle.
  private static func withChannel<Value: Sendable>(
    _ handle: FileHandle, operation: @Sendable (DispatchIO) async throws -> Value
  ) async throws -> Value {
    try Task.checkCancellation()
    let cleanup = DispatchGroup()
    cleanup.enter()
    let channel = DispatchIO(
      type: .stream, fileDescriptor: handle.fileDescriptor, queue: .global()
    ) { _ in
      cleanup.leave()
    }
    let result: Result<Value, Error>
    do {
      result = .success(
        try await withTaskCancellationHandler {
          try await operation(channel)
        } onCancel: {
          channel.close(flags: .stop)
        })
    } catch {
      log.notice(
        "realtime.transfer_interrupted kind=\(String(reflecting: type(of: error)), privacy: .public)"
      )
      result = .failure(error)
    }
    channel.close()
    await withCheckedContinuation { continuation in
      cleanup.notify(queue: .global()) { continuation.resume() }
    }
    try Task.checkCancellation()
    return try result.get()
  }
}
