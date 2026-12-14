//
//  TranscriptionStreamTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Hummingbird
import Nimble
import Synchronization
import XCTest

@testable import LMDServeSupport

final class TranscriptionStreamTests: XCTestCase {
  private enum Failure: Error {
    case disconnected
    case interrupted
  }

  private final class Writer: ResponseBodyWriter, Sendable {
    let events = Mutex<[String]>([])
    let disconnected: Bool

    init(disconnected: Bool) {
      self.disconnected = disconnected
    }

    func write(_ buffer: ByteBuffer) throws {
      events.withLock { $0.append(String(buffer: buffer)) }
      if disconnected { throw Failure.disconnected }
    }

    func finish(_: HTTPFields?) {
      events.withLock { $0.append("finished") }
    }
  }

  func testWriterFailureCancelsAndJoinsRecognitionBeforeReturning() async throws {
    let pending = AsyncStream<Void>.makeStream()
    defer { pending.continuation.finish() }
    let cancelled = Mutex(false)
    let response = try await TranscriptionStream.response { send in
      defer { cancelled.withLock { $0 = Task.isCancelled } }
      try await send(["type": "transcript.text.delta", "delta": "one"])
      var iterator = pending.stream.makeAsyncIterator()
      _ = await iterator.next()
      try Task.checkCancellation()
      throw Failure.interrupted
    }
    let writer = Writer(disconnected: true)
    do {
      try await response.body.write(writer)
      fail("The writer should report the disconnect.")
    } catch {
      guard case Failure.disconnected = error else { throw error }
      expect(cancelled.withLock { $0 }) == true
      expect(writer.events.withLock { $0.count }) == 1
    }
  }

  func testRecognitionFailureAfterFirstSegmentEndsWithAnError() async throws {
    let response = try await TranscriptionStream.response { send in
      try await send(["type": "transcript.text.delta", "delta": "one"])
      throw Failure.interrupted
    }
    let writer = Writer(disconnected: false)
    try await response.body.write(writer)
    let parts = writer.events.withLock { $0 }
    expect(parts.count) == 3
    expect(parts.first).to(contain("transcript.text.delta"))
    expect(parts.dropFirst().first).to(contain(#""type":"error""#))
    expect(parts.last) == "finished"
  }
}
