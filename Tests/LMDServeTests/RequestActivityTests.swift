//
//  RequestActivityTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import Synchronization
import XCTest

@testable import LMDServeSupport
@testable import SwiftLMRuntime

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
    _ activity: RequestActivity,
    events: Events,
    lifetime: BackendLifetimeToken? = nil,
    requestID: UUID? = nil
  ) throws -> Events {
    let result = BackendChatResult.streaming(
      statusCode: 200,
      contentType: "text/event-stream",
      events: events,
      appendDoneFrame: true,
      lifetimeToken: lifetime)
    let observed = activity.observe(id: requestID ?? submit(activity), result: result)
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

  private struct CacheStatus: Decodable {
    let mode: String?
    let turboKVBits: Double?

    private enum CodingKeys: String, CodingKey {
      case mode = "cache_mode"
      case turboKVBits = "turbo_kv_bits"
    }

    init(from decoder: Decoder) throws {
      let values = try decoder.container(keyedBy: CodingKeys.self)
      // Missing fields are valid. An explicit null must fail decoding.
      mode = values.contains(.mode) ? try values.decode(String.self, forKey: .mode) : nil
      turboKVBits =
        values.contains(.turboKVBits) ? try values.decode(Double.self, forKey: .turboKVBits) : nil
    }
  }

  private func cacheStatus(
    _ options: ChatLoadOptions?,
    endpoint: OpenAIChatEndpoint = .chatCompletions,
    contextLength: Int? = nil,
    modelType: String? = nil,
    fields: String = "",
    profile: ModelProfile? = nil
  ) throws -> CacheStatus {
    let body = Data(#"{"model":"tiny"\#(fields)}"#.utf8)
    var ingress = try parseChatIngress(endpoint: endpoint, bodyData: body)
    if let profile { ingress = try ingress.applying(profile) }
    let request = prepareChatRequest(
      ingress: ingress,
      bodyData: ingress.bodyData,
      json: ingress.json,
      model: ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny"))
    let policy = RequestActivity.CachePolicy(
      request: request, options: options, contextLength: contextLength, modelType: modelType)
    let activity = RequestActivity()
    let id = submit(activity)
    expect(activity.snapshot().activeRequests.first?.cacheMode) == nil
    activity.update(id: id, phase: "prefill", cache: policy)
    activity.update(id: id, phase: "streaming")
    let active = try XCTUnwrap(activity.snapshot().activeRequests.first)
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    let data = try encoder.encode(active)
    return try JSONDecoder().decode(CacheStatus.self, from: data)
  }

  func testCacheModeUsesRequestThenProfileThenLoadedDefault() throws {
    let profile = try ModelProfile(
      modelID: "tiny", name: "local", data: Data(#"{"kv_bits":8}"#.utf8))
    let options = ChatLoadOptions(kvBits: .four)
    let loaded = try cacheStatus(options)
    expect(loaded.mode) == "affine4"
    for endpoint in [OpenAIChatEndpoint.chatCompletions, .completions] {
      let profiled = try cacheStatus(options, endpoint: endpoint, profile: profile)
      expect(profiled.mode) == "affine8"
      let explicit = try cacheStatus(
        options, endpoint: endpoint, fields: #","kv_bits":4"#, profile: profile)
      expect(explicit.mode) == "affine4"
    }
  }

  func testFlintAllowsAffineOverridesWithACappedContext() throws {
    for endpoint in [OpenAIChatEndpoint.chatCompletions, .completions] {
      let flint = try cacheStatus(
        nil, endpoint: endpoint, contextLength: 512, modelType: "flint", fields: #","kv_bits":8"#)
      expect(flint.mode) == "affine8"
      let rotating = try cacheStatus(
        nil, endpoint: endpoint, contextLength: 512, modelType: "qwen3", fields: #","kv_bits":8"#)
      expect(rotating.mode) == nil
    }
  }

  func testCacheModeReportsTheTurboQuantPolicyOnlyWhenEligible() throws {
    let options = ChatLoadOptions(turboKVBits: .twoAndHalf)
    let turbo = try cacheStatus(options)
    expect(turbo.mode) == "turboquant"
    expect(turbo.turboKVBits) == 2.5
    let defaults = try cacheStatus(ChatLoadOptions(turboKV: true))
    expect(defaults.turboKVBits) == 3
    let capped = try cacheStatus(options, contextLength: 512)
    expect(capped.mode) == "native"
    expect(capped.turboKVBits) == nil
    let overridden = try cacheStatus(options, fields: #","kv_bits":8"#)
    expect(overridden.mode) == "affine8"
    expect(overridden.turboKVBits) == nil
  }

  func testCacheModeDistinguishesActiveStorageFromPromptSnapshots() throws {
    for format in [ChatLoadOptions.KVFormat.bf16, .int8, .nvfp4] {
      let stored = try cacheStatus(ChatLoadOptions(kvFormat: format), contextLength: 512)
      expect(stored.mode) == format.rawValue
    }
    let disk = try cacheStatus(ChatLoadOptions(activeKVDiskMB: 8))
    expect(disk.mode) == "active_disk"
    let snapshots = try cacheStatus(ChatLoadOptions(promptCacheDiskMB: 8))
    expect(snapshots.mode) == "native"
    let count = try cacheStatus(nil, endpoint: .countTokens)
    expect(count.mode) == nil
    let conflict = try cacheStatus(nil, contextLength: 512, fields: #","kv_bits":4"#)
    expect(conflict.mode) == nil
    let invalid = try cacheStatus(nil, fields: #","kv_bits":"4""#)
    expect(invalid.mode) == nil
    let cluster = try cacheStatus(ChatLoadOptions(cluster: .init(plan: Data())))
    expect(cluster.mode) == nil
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

}

// MARK: - Stream progress

extension RequestActivityTests {
  func testPrefillWaitsForGeneratedOutputWithoutProgressEvents() async throws {
    for choice in [
      #"{"delta":{"content":"猫"}}"#,
      #"{"text":"hello"}"#,
      #"{"delta":{"reasoning_content":"thinking"}}"#,
      #"{"delta":{"tool_calls":[{"index":0,"function":{"name":"lookup"}}]}}"#,
    ] {
      let activity = RequestActivity()
      let id = submit(activity)
      activity.update(id: id, phase: "prefill")
      let (events, producer) = Events.makeStream()
      let stream = try observe(activity, events: events, requestID: id)
      var iterator = stream.makeAsyncIterator()
      expect(activity.snapshot().activeRequests.first?.phase) == "prefill"

      let role = #"data: {"choices":[{"delta":{"role":"assistant","content":"","tool_calls":[]}}]}"#
      let bytes = Data("data: {\"choices\":[\(choice)]}\r\n\r\n".utf8)
      for part in [Data(": connected\r\n\r\n".utf8), Data((role + "\n\n").utf8), bytes.prefix(12)] {
        producer.yield(.rawBytes(part))
        _ = try await iterator.next()
        expect(activity.snapshot().activeRequests.first?.phase) == "prefill"
      }
      producer.yield(.rawBytes(bytes.dropFirst(12)))
      _ = try await iterator.next()
      let snapshot = activity.snapshot().activeRequests.first
      expect(snapshot?.phase) == "streaming"
      expect(snapshot?.generatedTokens) == nil
      producer.finish()
      _ = try await iterator.next()
    }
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
    expect(prefillSnapshot?.phase) == "prefill"
    expect(prefillSnapshot?.processedPromptTokens) == 12
    expect(prefillSnapshot?.promptTokens) == 18
    expect(prefillSnapshot?.cachedPromptTokens) == 8
    expect(prefillSnapshot?.generatedTokens) == nil

    let full = #"data: {"prompt_progress":{"total":18,"cache":8,"processed":18,"time_ms":2}}"#
    producer.yield(.rawBytes(Data((full + "\n\n").utf8)))
    _ = try await iterator.next()
    expect(activity.snapshot().activeRequests.first?.phase) == "prefill"
    expect(activity.snapshot().activeRequests.first?.generatedTokens) == nil

    let generation = #"data: {"generation_progress":{"generated":4}}"#
    producer.yield(.rawBytes(Data((generation + "\n\n" + generation + "\n\n").utf8)))
    _ = try await iterator.next()
    expect(activity.snapshot().activeRequests.first?.phase) == "streaming"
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
