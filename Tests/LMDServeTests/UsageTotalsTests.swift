//
//  UsageTotalsTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class UsageTotalsTests: XCTestCase {
  private actor Samples {
    var values: [ChatUsage] = []

    func record(_ usage: ChatUsage) {
      values.append(usage)
    }
  }

  private struct Report: Decodable {
    let enabled: Bool
    let hours: [UsageTotals.Hour]
  }

  private func report(_ totals: UsageTotals, query: String? = nil) throws -> Report {
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    return try decoder.decode(Report.self, from: totals.report(enabled: true, query: query))
  }

  private func buffered(_ body: String, status: Int = 200) async throws -> [ChatUsage] {
    let data = Data(body.utf8)
    let original = BackendChatResult.buffered(
      statusCode: status, contentType: "application/json", body: data)
    let samples = Samples()
    let observed = await ChatUsage.observe(original) { await samples.record($0) }
    guard case .buffered(_, _, let reply) = observed else {
      throw UsageTotals.Failure.invalidArchive
    }
    expect(reply) == data
    return await samples.values
  }

  func testPersistsReportedCountsByModelAndHour() async throws {
    let complete = try await buffered(
      """
      {"choices":[{"text":"private response"}],"usage":{"prompt_tokens":8,
       "completion_tokens":3,"prompt_tokens_details":{"cached_tokens":0}}}
      """
    )
    let partial = try await buffered(#"{"usage":{"completion_tokens":2}}"#)
    let sample = try XCTUnwrap(complete.first)
    let other = try XCTUnwrap(partial.first)
    let start = Date(timeIntervalSince1970: 0)
    var totals = UsageTotals()
    try totals.record(sample, modelID: "org/model", at: start)
    try totals.record(other, modelID: "org/model", at: start.addingTimeInterval(3_599))
    try totals.record(sample, modelID: "org/model", at: start.addingTimeInterval(3_600))
    try totals.record(other, modelID: "second", at: start)
    let archive = try totals.archive()
    expect(archive.contains(Data("private response".utf8))) == false
    let restored = try UsageTotals(archive: archive)
    let all = try report(restored)
    expect(all.enabled) == true
    expect(all.hours.count) == 3
    let unknown = try XCTUnwrap(all.hours.first { $0.model == "second" })
    expect(unknown.cachedTokens) == nil
    expect(unknown.inputTokens) == nil
    expect(unknown.cacheReports) == 0
    let filter = "model=org%2Fmodel&from=1970-01-01T00:00:00Z&to=1970-01-01T01:00:00Z"
    let filtered = try report(restored, query: filter)
    expect(filtered.hours.count) == 1
    let hour = try XCTUnwrap(filtered.hours.first)
    expect(hour.hour) == start
    expect(hour.responses) == 2
    expect(hour.inputTokens) == 8
    expect(hour.inputReports) == 1
    expect(hour.completionTokens) == 5
    expect(hour.completionReports) == 2
    expect(hour.cachedTokens) == 0
    expect(hour.cacheReports) == 1
  }

  func testOmitsMissingInvalidAndFailedUsage() async throws {
    for raw in [
      #"{"choices":[]}"#, #"{"usage":null}"#, #"{"usage":{}}"#,
      #"{"usage":{"prompt_tokens":-1}}"#,
      #"{"usage":{"prompt_tokens":1,"prompt_tokens_details":{"cached_tokens":2}}}"#,
    ] {
      let samples = try await buffered(raw)
      expect(samples.isEmpty) == true
    }
    let failed = try await buffered(#"{"usage":{"completion_tokens":2}}"#, status: 500)
    expect(failed.isEmpty) == true
  }

  func testRejectsInvalidRangesAndUnreadableArchives() {
    let totals = UsageTotals()
    for query in ["model=a&model=b", "from=bad", "to=1970-01-01T00:01:00Z", "unknown=1"] {
      expect(try totals.report(enabled: true, query: query)).to(throwError())
    }
    expect(try UsageTotals(archive: Data("broken".utf8))).to(throwError())
  }

  private func streamSamples(_ events: [BackendStreamEvent]) async throws -> [ChatUsage] {
    let samples = Samples()
    let original = BackendChatResult.streaming(
      statusCode: 200,
      contentType: "text/event-stream",
      events: AsyncThrowingStream { sink in
        for event in events { sink.yield(event) }
        sink.finish()
      },
      appendDoneFrame: true,
      lifetimeToken: nil
    )
    let reply = await ChatUsage.observe(original) { await samples.record($0) }
    guard case .streaming(_, _, let source, true, _) = reply else {
      throw UsageTotals.Failure.invalidArchive
    }
    var received: [BackendStreamEvent] = []
    for try await event in source { received.append(event) }
    expect(received) == events
    return await samples.values
  }

  private func stream(_ events: [BackendStreamEvent]) async throws -> ChatUsage {
    let recorded = try await streamSamples(events)
    expect(recorded.count) == 1
    return try XCTUnwrap(recorded.first)
  }

  func testSplitFinishTimingsCountTokensOnceWithoutUsage() async throws {
    let finish = """
      data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":null,\
      "timings":{"prompt_n":9,"predicted_n":3,"cache_n":4,"prompt_ms":12.5}}

      """
    let bytes = Data((finish + "\r\ndata: [DONE]\r\n\r\n").utf8)
    let sample = try await stream(bytes.map { .rawBytes(Data([$0])) })
    expect(sample.input) == 9
    expect(sample.completion) == 3
    expect(sample.cached) == 4
  }

  func testExplicitUsageWinsOverFinishTimingsInEitherOrderAndAlongsideInvalidTimings() async throws
  {
    let counts =
      #"{"prompt_tokens":12,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":0}}"#
    let timing = #"{"prompt_n":9,"predicted_n":3,"cache_n":4}"#
    let choice = #""choices":[{"text":"","finish_reason":"stop"}]"#
    let finish = #"data: {\#(choice),"timings":\#(timing)}"#
    let usage = #"data: {"choices":[],"usage":\#(counts)}"#
    let mixed = #"data: {\#(choice),"timings":{"predicted_n":"invalid"},"usage":\#(counts)}"#
    for payload in ["\(finish)\n\n\(usage)", "\(usage)\n\n\(finish)", mixed] {
      let sample = try await stream([.rawBytes(Data(payload.utf8))])
      expect(sample.input) == 12
      expect(sample.completion) == 7
      expect(sample.cached) == 0
    }
  }

  func testIncompleteInvalidAndNonterminalTimingsDoNotCreateUsage() async throws {
    let finish = #""choices":[{"finish_reason":"stop"}]"#
    let lines = [
      #"data: {\#(finish),"timings":{"predicted_n":4,"predicted_ms":5}}"#,
      #"data: {\#(finish),"timings":{"prompt_n":6,"predicted_n":2}}"#,
      #"data: {\#(finish),"timings":{"prompt_n":6,"predicted_n":2.5,"cache_n":3}}"#,
      #"data: {\#(finish),"timings":{"prompt_n":6,"predicted_n":-1,"cache_n":3}}"#,
      #"data: {\#(finish),"timings":{"prompt_n":6,"predicted_n":2,"cache_n":7}}"#,
      #"data: {"choices":[{"finish_reason":null}],"timings":{"prompt_n":6,"predicted_n":2,"cache_n":3}}"#,
    ]
    let samples = try await streamSamples([.rawBytes(Data(lines.joined(separator: "\n\n").utf8))])
    expect(samples).to(beEmpty())
  }

  func testCountsFragmentedStreamingUsageOnce() async throws {
    let final =
      #"data: {"usage":{"prompt_tokens":6,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":4}}}"#
    let bytes = Data(
      ("data: {\"usage\":null}\r\n\r\n" + final + "\r\n\r\n" + final + "\n\ndata: [DONE]\n\n").utf8)
    let usage = try await stream(bytes.map { .rawBytes(Data([$0])) })
    expect(usage.input) == 6
    expect(usage.completion) == 2
    expect(usage.cached) == 4
  }

  func testCountsTypedFinishWithoutInferringCacheUse() async throws {
    let sample = BackendUsage(promptTokens: 11, completionTokens: 2, totalTokens: 13)
    let usage = try await stream([
      .finish(id: "id", created: 1, model: "tiny", finishReason: "stop", usage: sample)
    ])
    expect(usage.input) == 11
    expect(usage.completion) == 2
    expect(usage.cached) == nil
  }
}
