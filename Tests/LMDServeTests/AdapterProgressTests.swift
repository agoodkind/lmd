//
//  AdapterProgressTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import XCTest

@testable import LMDServeSupport

final class AdapterProgressTests: XCTestCase {
  private typealias Fields = [String: JSONValue]

  private let usage = """
    {"prompt_tokens":8,"prompt_tokens_details":{"cached_tokens":5},"completion_tokens":3,
     "completion_tokens_details":{"reasoning_tokens":1}}
    """
  private let messageUsage: JSONValue = .object([
    "input_tokens": .int(3), "cache_read_input_tokens": .int(5), "output_tokens": .int(3),
    "output_tokens_details": .object(["thinking_tokens": .int(1)]),
  ])
  private let responseUsage: JSONValue = .object([
    "input_tokens": .int(8), "output_tokens": .int(3), "total_tokens": .int(11),
    "input_tokens_details": .object(["cached_tokens": .int(5), "cache_write_tokens": .int(0)]),
    "output_tokens_details": .object(["reasoning_tokens": .int(1)]),
  ])
  private let progress: [JSONValue] = [
    .object(["total": .int(8), "cache": .int(5), "processed": .int(5), "time_ms": .double(0.25)]),
    .object(["total": .int(8), "cache": .int(5), "processed": .int(8), "time_ms": .double(2.75)]),
  ]

  private func body(_ result: BackendChatResult, status: Int = 200) throws -> Fields {
    guard case let .buffered(code, _, data) = result, code == status else {
      throw OpenAIResponses.Failure.backend
    }
    return try JSONDecoder().decode(Fields.self, from: data)
  }

  private func buffered(usage: String, timings: String? = nil) -> BackendChatResult {
    let timingField = timings.map { #","timings":\#($0)"# } ?? ""
    let json = """
      {"id":"a","choices":[{"message":{"content":"猫","reasoning_content":"inspect"},
       "finish_reason":"stop"}],"usage":\(usage)\(timingField)}
      """
    return .buffered(statusCode: 200, contentType: "application/json", body: Data(json.utf8))
  }

  func testBufferedAdaptersDistinguishCachedAndUncachedInput() async throws {
    let result = buffered(usage: usage)
    let message = try body(AnthropicMessages.response(result, model: "tiny"))
    expect(message["usage"]) == messageUsage
    let store = OpenAIResponses()
    let request = try await store.prepare(Data(#"{"model":"tiny","input":"Q"}"#.utf8))
    let response = try body(await store.response(result, for: request))
    expect(response["usage"]) == responseUsage
  }

  func testMissingCacheDetailsKeepLegacyUsageAndInvalidCountsFail() async throws {
    let store = OpenAIResponses()
    let request = try await store.prepare(Data(#"{"model":"tiny","input":"Q"}"#.utf8))
    let legacy = buffered(usage: #"{"prompt_tokens":8,"completion_tokens":3}"#)
    let message = try body(AnthropicMessages.response(legacy, model: "tiny"))
    let response = try body(await store.response(legacy, for: request))
    expect(message["timings"]) == nil
    expect(response["timings"]) == nil
    expect(message["usage"]) == .object(["input_tokens": .int(8), "output_tokens": .int(3)])
    expect(response["usage"])
      == .object([
        "input_tokens": .int(8), "output_tokens": .int(3), "total_tokens": .int(11),
      ])
    let invalid = buffered(
      usage:
        #"{"prompt_tokens":8,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":9}}"#)
    _ = try body(AnthropicMessages.response(invalid, model: "tiny"), status: 502)
    _ = try body(await store.response(invalid, for: request), status: 502)
  }

  private func splitStream(
    countsJSON: String? = nil, timings: String? = nil, finish: String = "tool_calls"
  ) -> BackendChatResult {
    let counts = (countsJSON ?? usage).replacingOccurrences(of: "\n", with: "")
    let timingField = timings.map { #","timings":\#($0)"# } ?? ""
    let empty = #"{"index":0,"delta":{}}"#
    let call = #"{"index":0,"id":"c","function":{"name":"read","arguments":"{}"}}"#
    let input = """
      data: {"id":"a","choices":[\(empty)],"prompt_progress":{"total":8,"cache":5,"processed":5,"time_ms":0.25}}

      data: {"id":"a","choices":[\(empty)],"prompt_progress":{"total":8,"cache":5,"processed":8,"time_ms":2.75}}

      data: {"id":"a","choices":[{"delta":{"reasoning_content":"inspect","content":"猫"}}]}

      data: {"id":"a","choices":[{"delta":{"tool_calls":[\(call)]}}]}

      data: {"choices":[{"finish_reason":"\(finish)"}]\(timingField)}

      data: {"choices":[],"usage":\(counts)}

      data: [DONE]


      """
    let events = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      for byte in input.utf8 { sink.yield(.rawBytes(Data([byte]))) }
      sink.finish()
    }
    return .streaming(
      statusCode: 200,
      contentType: "text/event-stream",
      events: events,
      appendDoneFrame: true,
      lifetimeToken: nil)
  }

  private func frames(_ result: BackendChatResult) async throws -> [Fields] {
    guard case .streaming(_, _, let events, false, _) = result else {
      throw OpenAIResponses.Failure.backend
    }
    var values: [Fields] = []
    for try await event in events {
      guard case .rawBytes(let data) = event,
        let frame = String(data: data, encoding: .utf8),
        let payload = frame.components(separatedBy: "data: ").last
      else { throw OpenAIResponses.Failure.backend }
      let value = try JSONDecoder().decode(Fields.self, from: Data(payload.utf8))
      guard case .string(let type) = value["type"] else { throw OpenAIResponses.Failure.backend }
      expect(frame.hasPrefix("event: \(type)\n")) == true
      values.append(value)
    }
    return values
  }

  func testMessagesProgressPingsPrecedeReasoningTextAndToolsWithoutOpeningBlocks() async throws {
    let events = try await frames(AnthropicMessages.response(splitStream(), model: "tiny"))
    expect(events.prefix(3).compactMap { $0["type"] }) == [
      .string("message_start"), .string("ping"), .string("ping"),
    ]
    let pings = events.filter { $0["type"] == .string("ping") }
    expect(pings.compactMap { $0["prompt_progress"] }) == progress
    expect(pings.compactMap { $0["index"] }).to(beEmpty())
    let blocks = events.filter { $0["type"] == .string("content_block_start") }
    expect(blocks.compactMap { $0["index"] }) == [.int(0), .int(1), .int(2)]
    expect(
      blocks.compactMap { event -> JSONValue? in
        guard case .object(let block) = event["content_block"] else { return nil }
        return block["type"]
      }) == [.string("thinking"), .string("text"), .string("tool_use")]
    expect(events.dropLast().last?["usage"]) == messageUsage
    expect(events.dropLast().last?["timings"]) == nil
    expect(events.last?["type"]) == .string("message_stop")
  }

  func testCacheDiagnosticsPreserveMemoryDiskAndExplicitNullInBothAdapters() async throws {
    let reports: [Fields] = [
      [
        "prefix_tokens": .int(5), "state_source": .string("memory"), "lost_state": .bool(false),
        "reuse_end": .string("prefix_end"), "reuse_end_tokens": .int(5),
      ],
      [
        "prefix_tokens": .int(7), "state_source": .string("disk"), "lost_state": .bool(true),
        "reuse_end": .string("kv_without_state"), "reuse_end_tokens": .int(2),
      ],
      [
        "prefix_tokens": .int(0), "state_source": .null, "lost_state": .bool(false),
        "reuse_end": .string("nothing_matched"), "reuse_end_tokens": .int(0),
      ],
      [
        "prefix_tokens": .int(6), "state_source": .null, "lost_state": .bool(true),
        "reuse_end": .string("disk_read_failed"), "reuse_end_tokens": .int(6),
      ],
    ]
    for report in reports {
      let reused = report["state_source"] == .null ? 0 : 5
      try await checkCacheUsage(report, cached: reused)
    }
  }

  func testBufferedTimingsPreserveCountsAndFractionalRatesWithoutDraftFields() async throws {
    let timings = """
      {"prompt_n":8,"cache_n":5,"predicted_n":3,"prompt_ms":12.34567890123,
       "predicted_ms":6.25,"prompt_per_second":243.000002187,"predicted_per_second":320}
      """
    let expected = try JSONDecoder().decode(JSONValue.self, from: Data(timings.utf8))
    let result = buffered(usage: usage, timings: timings)
    let message = try body(AnthropicMessages.response(result, model: "tiny"))
    expect(message["timings"]) == expected
    expect(message["usage"]) == messageUsage
    let store = OpenAIResponses()
    let request = try await store.prepare(Data(#"{"model":"tiny","input":"Q"}"#.utf8))
    let response = try body(await store.response(result, for: request))
    expect(response["timings"]) == expected
    expect(response["usage"]) == responseUsage
  }

  func testSplitFinishTimingsSurviveFollowingUsageInBothAdapters() async throws {
    let timings = """
      {"prompt_n":8,"cache_n":5,"predicted_n":3,"prompt_ms":12.34567890123,\
      "predicted_ms":6.25,"prompt_per_second":243.000002187,"predicted_per_second":320,\
      "draft_n":11,"draft_n_accepted":2}
      """
    let expected = try JSONDecoder().decode(JSONValue.self, from: Data(timings.utf8))
    let messages = try await frames(
      AnthropicMessages.response(splitStream(timings: timings), model: "tiny"))
    let delta = try XCTUnwrap(messages.first { $0["type"] == .string("message_delta") })
    expect(delta["timings"]) == expected
    expect(delta["usage"]) == messageUsage
    expect(messages.compactMap { $0["timings"] }) == [expected]

    for (reason, status) in [("tool_calls", "completed"), ("length", "incomplete")] {
      let store = OpenAIResponses()
      let input = #"{"model":"tiny","input":"Q","stream":true}"#
      let request = try await store.prepare(Data(input.utf8))
      let result = await store.response(splitStream(timings: timings, finish: reason), for: request)
      let events = try await frames(result)
      expect(events.last?["type"]) == .string("response.\(status)")
      guard case .object(let final) = events.last?["response"] else {
        throw OpenAIResponses.Failure.backend
      }
      expect(final["timings"]) == expected
      expect(final["usage"]) == responseUsage
      let saved = try body(await store.retrieve(request.id))
      expect(saved["timings"]) == expected
    }
  }

  private func checkCacheUsage(_ report: Fields, cached: Int) async throws {
    var details = report
    details["cached_tokens"] = .int(cached)
    let counts: Fields = [
      "prompt_tokens": .int(8), "prompt_tokens_details": .object(details),
      "completion_tokens": .int(3),
      "completion_tokens_details": .object(["reasoning_tokens": .int(1)]),
    ]
    let raw = try JSONEncoder().encode(counts)
    let json = try XCTUnwrap(String(data: raw, encoding: .utf8))
    let result = buffered(usage: json)
    var expected = report
    expected["input_tokens"] = .int(8 - cached)
    expected["cache_read_input_tokens"] = .int(cached)
    expected["output_tokens"] = .int(3)
    expected["output_tokens_details"] = .object(["thinking_tokens": .int(1)])
    let message = try body(AnthropicMessages.response(result, model: "tiny"))
    expect(message["usage"]) == .object(expected)
    let events = try await frames(
      AnthropicMessages.response(splitStream(countsJSON: json), model: "tiny"))
    expect(events.dropLast().last?["usage"]) == .object(expected)

    let store = OpenAIResponses()
    let request = try await store.prepare(Data(#"{"model":"tiny","input":"Q","store":false}"#.utf8))
    details["cache_write_tokens"] = .int(0)
    let translated: JSONValue = .object([
      "input_tokens": .int(8), "input_tokens_details": .object(details),
      "output_tokens": .int(3), "output_tokens_details": .object(["reasoning_tokens": .int(1)]),
      "total_tokens": .int(11),
    ])
    let response = try body(await store.response(result, for: request))
    expect(response["usage"]) == translated
    let stream = await store.response(splitStream(countsJSON: json), for: request)
    let replies = try await frames(stream)
    guard case .object(let final) = replies.last?["response"] else {
      throw OpenAIResponses.Failure.backend
    }
    expect(final["usage"]) == translated
  }

  func testResponsesProgressPreservesSequenceNumbersAndFinalStoredOutput() async throws {
    let store = OpenAIResponses()
    let input = #"{"model":"tiny","input":"Q","stream":true,"return_progress":true}"#
    let request = try await store.prepare(Data(input.utf8))
    let events = try await frames(store.response(splitStream(), for: request))
    for (number, event) in events.enumerated() { expect(event["sequence_number"]) == .int(number) }
    expect(events.prefix(4).compactMap { $0["type"] }) == [
      .string("response.created"), .string("response.in_progress"),
      .string("response.in_progress"), .string("response.in_progress"),
    ]
    let updates = events.filter { $0["prompt_progress"] != nil }
    expect(updates.compactMap { $0["prompt_progress"] }) == progress
    for update in updates {
      expect(update["response"]) == events.first?["response"]
      expect(update["output_index"]) == nil
    }
    let items = events.filter { $0["type"] == .string("response.output_item.added") }
    expect(items.compactMap { $0["output_index"] }) == [.int(0), .int(1), .int(2)]
    expect(events.last?["type"]) == .string("response.completed")
    let saved = try body(await store.retrieve(request.id))
    expect(events.last?["response"]) == .object(saved)
    expect(saved["usage"]) == responseUsage
    expect(saved["timings"]) == nil
    guard case .array(let output) = saved["output"] else { throw OpenAIResponses.Failure.backend }
    expect(
      output.compactMap { item -> JSONValue? in
        guard case .object(let fields) = item else { return nil }
        return fields["type"]
      }) == [.string("reasoning"), .string("message"), .string("function_call")]
  }
}
