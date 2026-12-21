//
//  RequestDeadlineTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMRuntime
import Synchronization
import XCTest

@testable import LMDServeSupport

final class RequestDeadlineTests: XCTestCase {
  private enum FixtureError: Error {
    case unexpectedResponse
  }

  private struct Expiry: Sendable {
    private let trigger = AsyncStream<Void>.makeStream()

    var deadline: RequestDeadline {
      RequestDeadline(instant: .now.advanced(by: .seconds(3_600))) { _ in
        var iterator = trigger.stream.makeAsyncIterator()
        _ = await iterator.next()
      }
    }

    func fire() {
      trigger.continuation.finish()
    }
  }

  private final class HeldWatchdog: Sendable {
    private let clock = Mutex(ContinuousClock.now)
    private let events = AsyncStream<Void>.makeStream()

    var deadline: RequestDeadline {
      let instant = clock.withLock { $0.advanced(by: .seconds(1)) }
      return RequestDeadline(
        instant: instant,
        now: { [self] in clock.withLock { $0 } },
        wait: { [self] _ in
          var iterator = events.stream.makeAsyncIterator()
          _ = await iterator.next()
        })
    }

    func expire() {
      clock.withLock { $0 = $0.advanced(by: .seconds(1)) }
    }
  }

  func testBufferedResponseCannotOutrunADelayedWatchdog() async throws {
    let watchdog = HeldWatchdog()
    do {
      _ = try await watchdog.deadline.run {
        watchdog.expire()
        return 200
      }
      fail("Expected the deadline to reject the response.")
    } catch {
      guard (error as? URLError)?.code == .timedOut else { throw error }
    }
  }

  func testStreamRejectsAChunkAfterTheDeadlineBeforeTheWatchdogRuns() async throws {
    let watchdog = HeldWatchdog()
    let source = AsyncThrowingStream<BackendStreamEvent, Error>.makeStream()
    let result = watchdog.deadline.observeStream(
      .streaming(
        statusCode: 200,
        contentType: "text/event-stream",
        events: source.stream,
        appendDoneFrame: false,
        lifetimeToken: nil))
    guard case .streaming(_, _, let events, _, _) = result else {
      throw FixtureError.unexpectedResponse
    }
    var iterator = events.makeAsyncIterator()
    let first = BackendStreamEvent.rawBytes(Data([1]))
    source.continuation.yield(first)
    let received = try await iterator.next()
    expect(received) == first
    watchdog.expire()
    source.continuation.yield(.rawBytes(Data([2])))
    source.continuation.finish()
    do {
      _ = try await iterator.next()
      fail("Expected the deadline to reject the chunk.")
    } catch {
      guard (error as? URLError)?.code == .timedOut else { throw error }
    }
  }

  func testPolicyRejectsInvalidTimeoutAndPriority() {
    let received = ContinuousClock.now
    let invalid: [Double] = [0, -1, .infinity, .nan, Double(Int32.max) + 1]
    for timeout in invalid {
      expect(try RequestPolicy(["timeout": .double(timeout)], receivedAt: received))
        .to(throwError(RequestPolicy.Invalid.timeout))
    }
    expect(try RequestPolicy(["timeout": .bool(true)], receivedAt: received))
      .to(throwError(RequestPolicy.Invalid.timeout))
    expect(try RequestPolicy(["timeout": .string("5")], receivedAt: received))
      .to(throwError(RequestPolicy.Invalid.timeout))
    expect(try RequestPolicy(["priority": .string("urgent")], receivedAt: received))
      .to(throwError(RequestPolicy.Invalid.priority))
    expect(try RequestPolicy(["priority": .int(1)], receivedAt: received))
      .to(throwError(RequestPolicy.Invalid.priority))
  }

  func testServeUsesRequestPriorityAndRestoresCallerPriority() async throws {
    let policy = try RequestPolicy(["priority": .string("foreground")], receivedAt: .now)
    let activity = RequestActivity()
    try await RequestPriority.$current.withValue(.background) {
      let result = try await policy.serve(id: UUID(), model: "tiny", activity: activity) {
        let data = Data(RequestPriority.current.rawValue.utf8)
        return .buffered(statusCode: 200, contentType: "text/plain", body: data)
      }
      guard case .buffered(200, _, let body) = result else {
        throw FixtureError.unexpectedResponse
      }
      expect(body) == Data("foreground".utf8)
      expect(RequestPriority.current) == .background
    }
    expect(activity.snapshot().requests.completed) == 1
  }

  func testExpiredRequestReturns504WithoutStartingOperation() async throws {
    let activity = RequestActivity()
    let called = Mutex(false)
    let received = ContinuousClock.now.advanced(by: .seconds(-2))
    let policy = try RequestPolicy(["timeout": .int(1)], receivedAt: received)
    let result = try await policy.serve(id: UUID(), model: "tiny", activity: activity) {
      called.withLock { $0 = true }
      return .buffered(statusCode: 200, contentType: "text/plain", body: Data())
    }
    guard case .buffered(504, _, _) = result else { throw FixtureError.unexpectedResponse }
    expect(called.withLock { $0 }) == false
    expect(activity.snapshot().requests.timedOut) == 1
    expect(activity.beginRelease()) == true
  }

  func testInjectedExpiryCancelsBlockedWorker() async throws {
    let expiry = Expiry()
    let blocked = AsyncStream<Void>.makeStream()
    let stopped = AsyncStream<Bool>.makeStream()
    blocked.continuation.onTermination = { @Sendable reason in
      if case .cancelled = reason { stopped.continuation.yield(true) }
      stopped.continuation.finish()
    }
    let worker = Task {
      try await expiry.deadline.run {
        var iterator = blocked.stream.makeAsyncIterator()
        expiry.fire()
        _ = await iterator.next()
      }
    }
    guard case .failure(let error) = await worker.result else {
      throw FixtureError.unexpectedResponse
    }
    expect((error as? URLError)?.code) == .timedOut
    var iterator = stopped.stream.makeAsyncIterator()
    let cancelled = await iterator.next()
    expect(cancelled) == true
  }

  func testStreamExpiryCancelsUpstreamAndCountsOneTimeout() async throws {
    let expiry = Expiry()
    let activity = RequestActivity()
    let policy = try RequestPolicy([:], receivedAt: .now)
    let source = AsyncThrowingStream<BackendStreamEvent, Error>.makeStream()
    let stopped = AsyncStream<Bool>.makeStream()
    source.continuation.onTermination = { @Sendable reason in
      if case .cancelled = reason { stopped.continuation.yield(true) }
      stopped.continuation.finish()
    }
    let result = try await policy.serve(id: UUID(), model: "tiny", activity: activity) {
      let upstream = BackendChatResult.streaming(
        statusCode: 200,
        contentType: "text/event-stream",
        events: source.stream,
        appendDoneFrame: false,
        lifetimeToken: nil)
      return expiry.deadline.observeStream(upstream)
    }
    guard case .streaming(200, "text/event-stream", let events, false, _) = result else {
      throw FixtureError.unexpectedResponse
    }
    let first = BackendStreamEvent.rawBytes(Data([1, 2]))
    source.continuation.yield(first)
    let consumer = Task {
      var iterator = events.makeAsyncIterator()
      guard try await iterator.next() == first else { throw FixtureError.unexpectedResponse }
      guard !activity.beginRelease() else { throw FixtureError.unexpectedResponse }
      expiry.fire()
      return try await iterator.next()
    }
    guard case .failure(let error) = await consumer.result else {
      throw FixtureError.unexpectedResponse
    }
    expect((error as? URLError)?.code) == .timedOut
    var iterator = stopped.stream.makeAsyncIterator()
    let cancelled = await iterator.next()
    expect(cancelled) == true
    let counts = activity.snapshot().requests
    expect(counts.submitted) == 1
    expect(counts.timedOut) == 1
    expect(counts.completed) == 0
    expect(counts.failed) == 0
    expect(counts.cancelled) == 0
    expect(activity.beginRelease()) == true
  }
}
