//
//  RequestActivityTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import Synchronization
import XCTest

@testable import LMDServeSupport

final class RequestActivityTests: XCTestCase {
  private typealias Events = AsyncThrowingStream<BackendStreamEvent, Error>

  private enum FixtureError: Error {
    case unexpectedResponse
    case lostConnection
  }

  private func submit(_ activity: RequestActivity) -> UUID {
    let id = UUID()
    let accepted = activity.begin(id: id, model: "tiny", priority: "normal", maxTokens: nil)
    expect(accepted) == true
    return id
  }

  private func observe(
    _ activity: RequestActivity, events: Events, lifetime: BackendLifetimeToken? = nil
  ) throws -> Events {
    let result = BackendChatResult.streaming(
      statusCode: 200,
      contentType: "text/event-stream",
      events: events,
      appendDoneFrame: true,
      lifetimeToken: lifetime)
    let observed = activity.observe(id: submit(activity), result: result)
    guard case let .streaming(200, "text/event-stream", stream, true, token) = observed,
      token === lifetime
    else { throw FixtureError.unexpectedResponse }
    return stream
  }

  func testReleaseAndAdmissionExcludeEachOther() async {
    let activity = RequestActivity()
    let id = UUID()
    async let admission = activity.begin(id: id, model: "tiny", priority: "high", maxTokens: 12)
    async let release = activity.beginRelease()
    let (admitted, releasing) = await (admission, release)
    expect(admitted) != releasing
    expect(activity.beginRelease()) == false
    if admitted {
      activity.end(id: id, outcome: .completed)
      expect(activity.beginRelease()) == true
    }
    expect(activity.snapshot().releasing) == true
    let blocked = activity.begin(id: UUID(), model: "tiny", priority: "low", maxTokens: nil)
    expect(blocked) == false
    activity.endRelease()
    _ = submit(activity)
    expect(activity.snapshot().requests.submitted) == (admitted ? 2 : 1)
  }

  func testSnapshotOrdersActiveRequestsAndReportsCurrentPhase() throws {
    let activity = RequestActivity()
    let ids = [UUID(), UUID()].sorted { $0.uuidString < $1.uuidString }
    for id in ids.reversed() {
      let accepted = activity.begin(id: id, model: "tiny", priority: "high", maxTokens: 12)
      expect(accepted) == true
    }
    activity.update(id: ids[0], phase: "prefill")
    let snapshot = activity.snapshot()
    expect(snapshot.activeRequests.map(\.id)) == ids
    let first = try XCTUnwrap(snapshot.activeRequests.first)
    expect(first.model) == "tiny"
    expect(first.priority) == "high"
    expect(first.phase) == "prefill"
    expect(first.maxNewTokens) == 12
    expect(snapshot.activeRequests.last?.phase) == "queued"
    expect(activity.beginRelease()) == false
  }

  func testSnapshotMeasuresAgeFromAdmission() {
    let start = ContinuousClock.now
    let clock = Mutex(start)
    let activity = RequestActivity { clock.withLock { $0 } }
    let id = submit(activity)
    expect(activity.snapshot().activeRequests.first?.ageMilliseconds) == 0

    clock.withLock { $0 += .milliseconds(525) }
    activity.update(id: id, phase: "prefill")
    clock.withLock { $0 += .microseconds(250) }
    expect(activity.snapshot().activeRequests.first?.ageMilliseconds) == 525.25
  }

  func testStreamReportsMeasuredCountsFromSplitFrames() async throws {
    let activity = RequestActivity()
    let (events, producer) = Events.makeStream()
    let stream = try observe(activity, events: events)
    var iterator = stream.makeAsyncIterator()

    let prefill = #"data: {"prompt_progress":{"total":18,"cache":8,"processed":12,"time_ms":1.5}}"#
    let bytes = Data(prefill.utf8)
    for part in [bytes.prefix(12), bytes.dropFirst(12)] {
      producer.yield(.rawBytes(part))
      _ = try await iterator.next()
      expect(activity.snapshot().activeRequests.first?.processedPromptTokens) == nil
    }
    producer.yield(.rawBytes(Data("\r\n\r\n".utf8)))
    _ = try await iterator.next()
    let prefillSnapshot = activity.snapshot().activeRequests.first
    expect(prefillSnapshot?.processedPromptTokens) == 12
    expect(prefillSnapshot?.promptTokens) == 18
    expect(prefillSnapshot?.cachedPromptTokens) == 8
    expect(prefillSnapshot?.generatedTokens) == nil

    let content = #"data: {"choices":[{"delta":{"content":"猫"}}]}"#
    producer.yield(.rawBytes(Data((content + "\n\n").utf8)))
    _ = try await iterator.next()
    expect(activity.snapshot().activeRequests.first?.generatedTokens) == nil

    let generation = #"data: {"generation_progress":{"generated":4}}"#
    producer.yield(.rawBytes(Data((generation + "\n\n" + generation + "\n\n").utf8)))
    _ = try await iterator.next()
    expect(activity.snapshot().activeRequests.first?.generatedTokens) == 4

    let finish =
      #"data: {"choices":[{"finish_reason":"stop"}],"timings":{"prompt_n":18,"predicted_n":7,"cache_n":8}}"#
    producer.yield(.rawBytes(Data((finish + "\n\n").utf8)))
    _ = try await iterator.next()
    expect(activity.snapshot().activeRequests.first?.processedPromptTokens) == 18
    expect(activity.snapshot().activeRequests.first?.generatedTokens) == 7

    let usage = BackendUsage(promptTokens: 18, completionTokens: 7, totalTokens: 25)
    producer.yield(.finish(id: "id", created: 1, model: "tiny", finishReason: "stop", usage: usage))
    _ = try await iterator.next()
    expect(activity.snapshot().activeRequests.first?.generatedTokens) == 7
    producer.finish()
    _ = try await iterator.next()
  }

  func testBufferedStatusClassifiesEachRequestOnceAndPreservesBody() throws {
    let activity = RequestActivity()
    let payload = Data([1, 2])
    for status in [200, 400, 503, 504] {
      let id = submit(activity)
      let result = BackendChatResult.buffered(
        statusCode: status, contentType: "application/json", body: payload)
      let observed = activity.observe(id: id, result: result)
      guard case let .buffered(code, "application/json", data) = observed
      else { throw FixtureError.unexpectedResponse }
      expect(code) == status
      expect(data) == payload
      activity.end(id: id, outcome: .cancelled)
    }
    let snapshot = activity.snapshot()
    expect(snapshot.activeRequests).to(beEmpty())
    expect(snapshot.requests.submitted) == 4
    expect(snapshot.requests.completed) == 1
    expect(snapshot.requests.timedOut) == 1
    expect(snapshot.requests.failed) == 2
    expect(snapshot.requests.cancelled) == 0
  }

  func testStreamRetainsActivityAndLifetimeThroughFinalEvent() async throws {
    let activity = RequestActivity()
    let finishes = Mutex(0)
    let lifetime = BackendLifetimeToken { finishes.withLock { $0 += 1 } }
    let (events, producer) = Events.makeStream()
    let stream = try observe(activity, events: events, lifetime: lifetime)
    let event = BackendStreamEvent.rawBytes(Data([1, 2]))
    producer.yield(event)
    var iterator = stream.makeAsyncIterator()
    let first = try await iterator.next()
    expect(first) == event
    expect(activity.snapshot().activeRequests.first?.phase) == "streaming"
    expect(activity.beginRelease()) == false
    producer.finish()
    let last = try await iterator.next()
    expect(last) == nil
    expect(activity.snapshot().requests.completed) == 1
    await lifetime.finish()
    expect(finishes.withLock { $0 }) == 1
    expect(activity.beginRelease()) == true
  }

  func testCancellingConsumerEndsAnOpenStreamOnce() async throws {
    let activity = RequestActivity()
    let (events, producer) = Events.makeStream()
    let stream = try observe(activity, events: events)
    let (started, signal) = AsyncStream<Void>.makeStream()
    let consumer = Task {
      for try await _ in stream {
        signal.yield()
      }
    }
    producer.yield(.rawBytes(Data([1])))
    var ready = started.makeAsyncIterator()
    _ = await ready.next()
    consumer.cancel()
    _ = await consumer.result
    producer.finish()
    let snapshot = activity.snapshot()
    expect(snapshot.requests.cancelled) == 1
    expect(snapshot.requests.completed) == 0
    expect(snapshot.requests.failed) == 0
    expect(activity.beginRelease()) == true
  }

  func testStreamErrorPropagatesAndReleasesActivity() async throws {
    let activity = RequestActivity()
    let (events, producer) = Events.makeStream()
    let stream = try observe(activity, events: events)
    producer.finish(throwing: FixtureError.lostConnection)
    let consumer = Task {
      var iterator = stream.makeAsyncIterator()
      return try await iterator.next()
    }
    guard case .failure(let error) = await consumer.result else {
      throw FixtureError.unexpectedResponse
    }
    expect(error as? FixtureError) == .lostConnection
    expect(activity.snapshot().requests.failed) == 1
    expect(activity.beginRelease()) == true
  }
}
