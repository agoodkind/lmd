//
//  RealtimePipeTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Foundation
import Nimble
import SwiftLMRuntime
import XCTest

@testable import LMDServeSupport

final class RealtimePipeTests: XCTestCase {
  private typealias Command = RealtimeSpeech.Command

  private func loopback(_ handles: Pipe) -> RealtimePipe {
    RealtimePipe(input: handles.fileHandleForReading, output: handles.fileHandleForWriting)
  }

  func testReadsLargeBinaryFrameAndNextMessageBeforeEOF() async throws {
    let handles = Pipe()
    let pipe = loopback(handles)
    let command = Command.audio(Data(repeating: 0xFF, count: 262_144))
    async let first = pipe.read(Command.self)
    try await pipe.write(command)
    let received = try await first
    expect(received) == command
    try await pipe.write(Command.stop)
    try handles.fileHandleForWriting.close()
    let stop = try await pipe.read(Command.self)
    expect(stop) == .stop
    let end = try await pipe.read(Command.self)
    expect(end == nil) == true
  }

  func testRejectsIncompleteOversizedAndNonbinaryFrames() async throws {
    let encoder = PropertyListEncoder()
    encoder.outputFormat = .xml
    let xml = try encoder.encode(Command.stop)
    let prefix = try ClusterFrame.prefix(for: xml.count)
    let oversized = try ClusterFrame.prefix(for: RealtimePipe.frameLimit + 1)
    let cases: [(Data, RealtimePipe.Failure)] = [
      (Data(prefix.dropLast()), .truncated),
      (prefix, .truncated),
      (prefix + xml.dropLast(), .truncated),
      (Data(count: ClusterFrame.prefixSize), .invalidLength),
      (oversized, .invalidLength),
      (prefix + xml, .invalidFormat),
    ]
    for (bytes, expected) in cases {
      let handles = Pipe()
      let pipe = loopback(handles)
      try handles.fileHandleForWriting.write(contentsOf: bytes)
      try handles.fileHandleForWriting.close()
      do {
        _ = try await pipe.read(Command.self)
        fail("The speech host accepted a malformed message.")
      } catch let failure as RealtimePipe.Failure {
        guard failure == expected else { throw failure }
      }
    }
  }

  func testOversizedWriteLeavesTheNextFrameIntact() async throws {
    let handles = Pipe()
    let pipe = loopback(handles)
    do {
      try await pipe.write(Command.audio(Data(count: RealtimePipe.frameLimit + 1)))
      fail("The sender accepted an oversized message.")
    } catch let failure as RealtimePipe.Failure {
      guard failure == .invalidLength else { throw failure }
    }
    try await pipe.write(RealtimeSpeech.Event.delta("Café"))
    let event = try await pipe.read(RealtimeSpeech.Event.self)
    expect(event) == .delta("Café")
  }

  func testCancellationInterruptsAReadWithAnOpenWriter() async throws {
    let handles = Pipe()
    let pipe = loopback(handles)
    let pending = AsyncStream<Void>.makeStream()
    let reader = Task {
      try await pipe.read(Command.self) { pending.continuation.finish() }
    }
    var started = pending.stream.makeAsyncIterator()
    _ = await started.next()
    reader.cancel()
    guard case .failure(let error) = await reader.result else {
      fail("The reader ignored cancellation.")
      return
    }
    guard error is CancellationError else { throw error }
    try handles.fileHandleForWriting.write(contentsOf: Data([1]))
    let byte = try handles.fileHandleForReading.read(upToCount: 1)
    expect(byte) == Data([1])
  }

  func testCancellationInterruptsAWriteWithAnOpenReader() async throws {
    let handles = Pipe()
    let pipe = loopback(handles)
    let writer = Task {
      try await pipe.write(Command.audio(Data(count: 524_288)))
    }
    // Read only the first byte. The rest of this frame exceeds the pipe's capacity.
    let descriptor = handles.fileHandleForReading.fileDescriptor
    let count: Int = try await withCheckedThrowingContinuation { continuation in
      DispatchIO.read(
        fromFileDescriptor: descriptor, maxLength: 1, runningHandlerOn: .global()
      ) { data, error in
        guard error == 0 else {
          continuation.resume(throwing: NSError(domain: NSPOSIXErrorDomain, code: Int(error)))
          return
        }
        continuation.resume(returning: data.count)
      }
    }
    expect(count) == 1
    writer.cancel()
    guard case .failure(let error) = await writer.result else {
      fail("The writer ignored cancellation.")
      return
    }
    guard error is CancellationError else { throw error }
    try handles.fileHandleForWriting.close()
  }

  func testDisconnectedReaderReturnsABrokenPipeError() async throws {
    let handles = Pipe()
    let pipe = loopback(handles)
    try handles.fileHandleForReading.close()
    do {
      try await pipe.write(Command.stop)
      fail("The sender wrote a message after the reader disconnected.")
    } catch {
      let failure = error as NSError
      guard failure.domain == NSPOSIXErrorDomain, failure.code == Int(EPIPE) else { throw error }
    }
  }
}
