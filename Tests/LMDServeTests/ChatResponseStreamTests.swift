//
//  ChatResponseStreamTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Hummingbird
import Nimble
import Synchronization
import XCTest

@testable import LMDServeSupport

final class ChatResponseStreamTests: XCTestCase {
  private final class Writer: ResponseBodyWriter, Sendable {
    let parts = Mutex<[String]>([])

    func write(_ buffer: ByteBuffer) {
      parts.withLock { $0.append(String(buffer: buffer)) }
    }

    func finish(_: HTTPFields?) {
      parts.withLock { $0.append("finished") }
    }
  }

  func testDisconnectCancelsPendingEventWithoutWritingDone() async throws {
    let waiting = AsyncStream<Void>.makeStream()
    let pending = AsyncStream<Void>.makeStream()
    let cancelled = Mutex(false)
    let finishes = Mutex(0)
    let lifetime = BackendLifetimeToken { finishes.withLock { $0 += 1 } }
    let readNext: @Sendable () async -> BackendStreamEvent? = {
      waiting.continuation.finish()
      var iterator = pending.stream.makeAsyncIterator()
      _ = await iterator.next()
      cancelled.withLock { $0 = Task.isCancelled }
      return nil
    }
    let events = AsyncThrowingStream(unfolding: readNext)
    let response = try await ChatResponseStream.response { send in
      try await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask {
          defer { waiting.continuation.finish() }
          try await send(
            .streaming(
              statusCode: 200,
              contentType: "text/event-stream",
              events: events,
              appendDoneFrame: true,
              lifetimeToken: lifetime))
        }
        var ready = waiting.stream.makeAsyncIterator()
        _ = await ready.next()
        // Hummingbird cancels the operation when it detects the inbound close.
        group.cancelAll()
        pending.continuation.finish()
        try await group.waitForAll()
      }
    }

    let writer = Writer()
    do {
      try await response.body.write(writer)
      fail("The disconnect must interrupt the response.")
    } catch {
      guard error is CancellationError else { throw error }
      expect(cancelled.withLock { $0 }) == true
    }
    expect(writer.parts.withLock { $0 }).to(beEmpty())
    expect(finishes.withLock { $0 }) == 1
  }

  func testCompletionPreservesHeadersAndEventOrder() async throws {
    let finishes = Mutex(0)
    let lifetime = BackendLifetimeToken { finishes.withLock { $0 += 1 } }
    let events = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      sink.yield(.rawBytes(Data("first".utf8)))
      sink.yield(.rawBytes(Data("second".utf8)))
      sink.finish()
    }
    let response = try await ChatResponseStream.response { send in
      try await send(
        .streaming(
          statusCode: 202,
          contentType: "text/event-stream",
          events: events,
          appendDoneFrame: true,
          lifetimeToken: lifetime))
    }
    expect(response.status) == .accepted
    expect(response.headers[.contentType]) == "text/event-stream"
    expect(response.headers[.cacheControl]) == "no-cache"
    let writer = Writer()
    try await response.body.write(writer)
    expect(writer.parts.withLock { $0 }) == ["first", "second", "data: [DONE]\n\n", "finished"]
    expect(finishes.withLock { $0 }) == 1
  }
}
