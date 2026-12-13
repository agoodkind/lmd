//
//  BenchOrchestratorTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon
import Nimble
import Synchronization
import XCTest

@testable import SwiftLMRuntime

private final class FakeBackend: MeasuredBenchBackend, @unchecked Sendable {
  struct Call: Equatable {
    let model: String
    let variant: String
    let prompt: String
  }

  var loaded: [String] = []
  var calls: [Call] = []
  var failModelID: String?
  var failCellPattern: String?
  var beforeReply: (@Sendable (String) async -> Void)?
  private let syncQ = DispatchQueue(label: "bench-fake-backend")

  func loadIfNeeded(_ model: BenchModelSpec) throws {
    try syncQ.sync {
      if failModelID == model.id {
        throw NSError(domain: "fake", code: 1)
      }
      loaded.append(model.id)
    }
  }

  func runChat(
    model _: BenchModelSpec,
    variant _: BenchVariant,
    systemPrompt _: String,
    userContent _: String,
    timeout _: TimeInterval
  ) throws -> Data {
    fail("The orchestrator skipped the measured request.")
    throw URLError(.unsupportedURL)
  }

  func runMeasuredChat(
    model: BenchModelSpec,
    variant: BenchVariant,
    systemPrompt: String,
    userContent _: String,
    timeout _: TimeInterval
  ) async throws -> BenchChatResult {
    let prefixLength = 16
    let failureCode = 2
    let shouldFail = syncQ.sync { () -> Bool in
      calls.append(
        Call(
          model: model.id,
          variant: variant.name,
          prompt: String(systemPrompt.prefix(prefixLength))
        ))
      if let pattern = failCellPattern {
        return systemPrompt.contains(pattern)
      }
      return false
    }
    await beforeReply?(systemPrompt)
    if shouldFail {
      throw NSError(domain: "fake", code: failureCode)
    }
    return BenchChatResult(
      response: Data(#"{"ok": true}"#.utf8),
      metrics: BenchChatMetrics(
        elapsedSeconds: 1,
        firstTokenSeconds: 1,
        lastTokenSeconds: 1,
        promptTokens: 1,
        completionTokens: 1,
        cachedTokens: nil
      )
    )
  }

  func unload(_: BenchModelSpec) {
    // The fake does not start a server.
  }
}

final class BenchOrchestratorTests: XCTestCase {
  private let tempDir = FileManager.default.temporaryDirectory
    .appendingPathComponent("bench-orch-\(UUID().uuidString)")

  override func setUpWithError() throws {
    try super.setUpWithError()
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
  }

  override func tearDown() {
    try? FileManager.default.removeItem(at: tempDir)
    super.tearDown()
  }

  private func makeConfig(
    prompts: [(name: String, body: String)],
    models: [BenchModelSpec],
    variants: [BenchVariant],
    parallelism: Int = 1
  ) throws -> BenchConfig {
    let pd = tempDir.appendingPathComponent("prompts")
    let rd = tempDir.appendingPathComponent("results")
    try FileManager.default.createDirectory(at: pd, withIntermediateDirectories: true)
    for prompt in prompts {
      try Data(prompt.body.utf8).write(to: pd.appendingPathComponent(prompt.name))
    }
    return BenchConfig(
      promptsDir: pd.path,
      resultsDir: rd.path,
      models: models,
      variants: variants,
      parallelismPerModel: parallelism
    )
  }

  func testRunsEveryCellInMatrix() async throws {
    let cfg = try makeConfig(
      prompts: [
        (name: "review-a.txt", body: "ask a"),
        (name: "review-b.txt", body: "ask b"),
        (name: "chat-x.txt", body: "ask x"),
      ],
      models: [
        BenchModelSpec(id: "m1"),
        BenchModelSpec(id: "m2"),
      ],
      variants: [
        BenchVariant(name: "review", promptGlob: "review-*.txt"),
        BenchVariant(name: "chat", promptGlob: "chat-*.txt"),
      ]
    )
    let backend = FakeBackend()
    let orch = BenchOrchestrator(config: cfg, backend: backend)
    let (done, failed) = await orch.run()
    expect(done) == 6
    expect(failed) == 0
    expect(backend.loaded) == ["m1", "m2"]
    expect(backend.calls.count) == 6
  }

  func testSkipsExistingResults() async throws {
    let cfg = try makeConfig(
      prompts: [
        (name: "review-a.txt", body: "x")
      ],
      models: [BenchModelSpec(id: "m1")],
      variants: [BenchVariant(name: "review", promptGlob: "review-*.txt")]
    )
    // Pre-populate result
    let path = BenchCell(
      model: BenchModelSpec(id: "m1"),
      variant: BenchVariant(name: "review", promptGlob: "*"),
      promptFilename: "review-a.txt"
    ).resultPath(under: cfg.resultsDir)
    try FileManager.default.createDirectory(
      atPath: (path as NSString).deletingLastPathComponent,
      withIntermediateDirectories: true
    )
    try Data("stale".utf8).write(to: URL(fileURLWithPath: path))

    let backend = FakeBackend()
    let orch = BenchOrchestrator(config: cfg, backend: backend)
    let (done, failed) = await orch.run()
    expect(done) == 0
    expect(failed) == 0
    expect(backend.calls.isEmpty) == true
  }

  func testLoadFailureSkipsCellsForThatModelOnly() async throws {
    let cfg = try makeConfig(
      prompts: [(name: "r-a.txt", body: "x")],
      models: [
        BenchModelSpec(id: "broken"),
        BenchModelSpec(id: "ok"),
      ],
      variants: [BenchVariant(name: "r", promptGlob: "r-*.txt")]
    )
    let backend = FakeBackend()
    backend.failModelID = "broken"
    let orch = BenchOrchestrator(config: cfg, backend: backend)
    let (done, failed) = await orch.run()
    expect(done) == 1
    expect(failed) == 1
  }

  func testStreamingMetricsUseTokenCountsAndOnlyTimeTextDeltas() throws {
    var stream = BenchChatStream()
    let firstToken = 0.25
    let lastToken = 0.75
    let cachedTokens = 4
    let completionTokens = 6
    let expectedRate = 10.0
    let role = #"data: {"choices":[{"delta":{"role":"assistant","content":""}}]}"#
    let reasoning = #"data: {"choices":[{"delta":{"reasoning_content":"why"}}]}"#
    let answer = #"data: {"choices":[{"delta":{"content":"hello world"}}]}"#
    let finish = #"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#
    let usage = """
      data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":6,\
      "prompt_tokens_details":{"cached_tokens":4},\
      "dflash":{"proposed_tokens":8,"accepted_tokens":4,"verify_cycles":2,"verify_ms":18,"elapsed_ms":30}}}
      """
    _ = try stream.consume(role, elapsed: 0)
    _ = try stream.consume(reasoning, elapsed: firstToken)
    _ = try stream.consume(answer, elapsed: lastToken)
    _ = try stream.consume(finish, elapsed: 1)
    _ = try stream.consume(usage, elapsed: 1)
    let result = try XCTUnwrap(stream.consume("data: [DONE]", elapsed: 1))
    expect(result.metrics.firstTokenSeconds) == firstToken
    expect(result.metrics.generationTokensPerSecond) == expectedRate
    expect(result.metrics.cachedTokens) == cachedTokens
    expect(result.metrics.completionTokens) == completionTokens
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let response = try decoder.decode(BenchChatStream.Envelope.self, from: result.response)
    let message = try XCTUnwrap(response.choices?.first?.message)
    expect(message.content) == "hello world"
    expect(message.reasoningContent) == "why"
    let benchmark = try XCTUnwrap(response.benchmark)
    expect(benchmark.firstTokenSeconds) == firstToken
    expect(benchmark.outputGapSeconds?.count) == 1
    expect(benchmark.outputGapSeconds?.median) == lastToken - firstToken
    expect(benchmark.generationTokensPerSecond) == expectedRate
    expect(benchmark.elapsedSeconds) == 1
    expect(benchmark.dflash?.acceptanceRate) == 0.5
    expect(benchmark.dflash?.verifyMs) == 18
    expect(response.usage?.dflash?.proposedTokens) == 8
  }

  func testOutputGapsExcludeKeepAliveAndFinalUsage() throws {
    var stream = BenchChatStream()
    let text = #"data: {"choices":[{"delta":{"content":"many tokens"}}]}"#
    _ = try stream.consume(text, elapsed: 0.5)
    _ = try stream.consume(": ping", elapsed: 1)
    _ = try stream.consume(text, elapsed: 1.5)
    _ = try stream.consume(text, elapsed: 1.75)
    _ = try stream.consume(text, elapsed: 2.25)
    let end = """
      data: {"choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":8}}
      """
    _ = try stream.consume(end, elapsed: 4)
    let result = try XCTUnwrap(stream.consume("data: [DONE]", elapsed: 5))
    let gaps = try XCTUnwrap(result.metrics.outputGapSeconds)
    expect(gaps.count) == 3
    expect(gaps.median) == 0.5
    expect(gaps.p95) == 1
    expect(gaps.maximum) == 1
  }

  private struct Pending: Sendable {
    let prompt: String
    let reply: CheckedContinuation<Void, Never>
  }

  private func controlledRequests(_ backend: FakeBackend) -> AsyncStream<Pending> {
    let requests = AsyncStream.makeStream(of: Pending.self)
    backend.beforeReply = { prompt in
      await withCheckedContinuation { reply in
        requests.continuation.yield(Pending(prompt: prompt, reply: reply))
      }
    }
    return requests.stream
  }

  func testCompletionReleasesOneSlotAndRateUsesModelWallTime() async throws {
    let limit = 2
    let config = try makeConfig(
      prompts: [("a.txt", "slow"), ("b.txt", "fail"), ("c.txt", "next")],
      models: [BenchModelSpec(id: "m1")],
      variants: [BenchVariant(name: "chat", promptGlob: "*.txt")],
      parallelism: limit
    )
    let backend = FakeBackend()
    backend.failCellPattern = "fail"
    let requests = controlledRequests(backend)
    let now = Mutex(ContinuousClock.now)
    let events = Mutex<[BenchEvent]>([])
    let runner = BenchOrchestrator(
      config: config,
      backend: backend,
      now: { now.withLock { $0 } },
      events: { event in events.withLock { $0.append(event) } }
    )
    let summary = Mutex<BenchModelMetrics?>(nil)
    runner.measurements = { measurement in
      if case .modelFinished(_, let metrics) = measurement {
        summary.withLock { $0 = metrics }
      }
    }
    async let counts = runner.run()
    var iterator = requests.makeAsyncIterator()
    guard let first = await iterator.next(), let second = await iterator.next() else {
      fail("The benchmark stopped before filling both slots.")
      return
    }
    let initial = [first, second].sorted { $0.prompt < $1.prompt }
    expect(initial.map(\.prompt)) == ["fail", "slow"]
    let started = events.withLock { recorded in
      recorded.compactMap { event -> String? in
        guard case .cellStarted(let cell) = event else { return nil }
        return cell.promptFilename
      }
    }
    expect(started) == ["a.txt", "b.txt"]
    initial[0].reply.resume()
    guard let replacement = await iterator.next() else {
      fail("The benchmark did not replace the failed request.")
      return
    }
    expect(replacement.prompt) == "next"
    let duration = 4.0
    now.withLock { $0 = $0.advanced(by: .seconds(duration)) }
    replacement.reply.resume()
    initial[1].reply.resume()
    let result = await counts
    expect(result.completed) == limit
    expect(result.failed) == 1
    let metrics = try XCTUnwrap(summary.withLock { $0 })
    expect(metrics.completionTokens) == limit
    expect(metrics.elapsedSeconds) == duration
    expect(metrics.outputTokensPerSecond) == Double(limit) / duration
  }

  func testNonPositiveParallelismFailsBeforeLoading() async throws {
    let config = try makeConfig(
      prompts: [("a.txt", "skip")],
      models: [BenchModelSpec(id: "m1")],
      variants: [BenchVariant(name: "chat", promptGlob: "*.txt")],
      parallelism: 0
    )
    let backend = FakeBackend()
    let result = await BenchOrchestrator(config: config, backend: backend).run()
    expect(result.failed) == 1
    expect(backend.loaded.isEmpty) == true
  }

}

// MARK: - BenchOrchestratorTests

extension BenchOrchestratorTests {
  func testSingleTokenDoesNotReportGenerationRateOrAssumeCacheMiss() throws {
    var stream = BenchChatStream()
    let answer = #"data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#
    let usage = #"data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#
    _ = try stream.consume(answer, elapsed: 0)
    _ = try stream.consume(usage, elapsed: 1)
    let result = try XCTUnwrap(stream.consume("data: [DONE]", elapsed: 1))
    expect(result.metrics.generationTokensPerSecond) == nil
    expect(result.metrics.cachedTokens) == nil
    let saved = try JSONDecoder().decode([String: JSONValue].self, from: result.response)
    guard case .object(let usageFields) = saved["usage"] else {
      fail("Expected saved usage.")
      return
    }
    expect(usageFields["prompt_tokens_details"]) == nil
    expect(usageFields["completion_tokens_details"]) == nil
    expect(saved["timings"]) == nil
  }

  func testFinishTimingsSurviveLaterUsageWithoutReplacingClientMeasurements() throws {
    let legacy = #"{"predicted_n":6,"predicted_ms":120,"predicted_per_second":50}"#
    let usage = """
      data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":6,\
      "prompt_tokens_details":{"cached_tokens":4},"timings":\(legacy)}}
      """
    for draft in ["", #","draft_n":9,"draft_n_accepted":3"#] {
      var stream = BenchChatStream()
      let timings = """
        {"prompt_n":8,"cache_n":4,"predicted_n":6,"prompt_ms":12.5,"predicted_ms":80,\
        "prompt_per_second":320,"predicted_per_second":62.5\(draft)}
        """
      let finish = #"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":\#(timings)}"#
      _ = try stream.consume(#"data: {"choices":[{"delta":{"content":"a"}}]}"#, elapsed: 0.25)
      _ = try stream.consume(#"data: {"choices":[{"delta":{"content":"b"}}]}"#, elapsed: 0.75)
      _ = try stream.consume(finish, elapsed: 1)
      _ = try stream.consume(usage, elapsed: 2)
      let result = try XCTUnwrap(stream.consume("data: [DONE]", elapsed: 3))
      let decoder = JSONDecoder()
      let saved = try decoder.decode([String: JSONValue].self, from: result.response)
      guard case .object(let counts) = saved["usage"],
        case .object(let measured) = saved["benchmark"]
      else {
        fail("Expected independent usage and benchmark fields.")
        return
      }
      let serverTimings = try decoder.decode(JSONValue.self, from: Data(timings.utf8))
      let usageTimings = try decoder.decode(JSONValue.self, from: Data(legacy.utf8))
      expect(saved["timings"]) == serverTimings
      expect(counts["timings"]) == usageTimings
      expect(measured["first_token_seconds"]) == .double(0.25)
      expect(measured["generation_tokens_per_second"]) == .int(10)
      expect(measured["elapsed_seconds"]) == .int(3)
      expect(result.metrics.generationTokensPerSecond) == 10
    }
  }

  func testStreamingBenchmarkPreservesReportedReasoningTokens() throws {
    let reasoningTokens = 3
    for reported in [0, reasoningTokens] {
      var stream = BenchChatStream()
      let answer = #"data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#
      let usage = """
        data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":5,\
        "prompt_tokens_details":{"cached_tokens":2,"state_source":"memory"},\
        "completion_tokens_details":{"reasoning_tokens":\(reported)}}}
        """
      _ = try stream.consume(answer, elapsed: 0)
      _ = try stream.consume(usage, elapsed: 1)
      let result = try XCTUnwrap(stream.consume("data: [DONE]", elapsed: 1))
      let saved = try JSONDecoder().decode([String: JSONValue].self, from: result.response)
      guard case .object(let counts) = saved["usage"] else {
        fail("Expected saved usage.")
        return
      }
      expect(counts["completion_tokens_details"]) == .object(["reasoning_tokens": .int(reported)])
      expect(counts["prompt_tokens_details"])
        == .object(["cached_tokens": .int(2), "state_source": .string("memory")])
    }
  }

  func testStreamingBenchmarkPreservesCacheDiagnosticsAndLegacyUsage() throws {
    for details in [
      #"{"cached_tokens":4}"#,
      """
      {"cached_tokens":4,"prefix_tokens":4,"state_source":"memory","lost_state":false,\
      "reuse_end":"prefix_end","reuse_end_tokens":4}
      """,
      """
      {"cached_tokens":2,"prefix_tokens":5,"state_source":"disk","lost_state":true,\
      "reuse_end":"kv_without_state","reuse_end_tokens":3}
      """,
      """
      {"cached_tokens":0,"prefix_tokens":3,"state_source":null,"lost_state":true,\
      "reuse_end":"disk_read_failed","reuse_end_tokens":3}
      """,
      """
      {"cached_tokens":0,"prefix_tokens":0,"state_source":null,"lost_state":false,\
      "reuse_end":"nothing_matched","reuse_end_tokens":0}
      """,
    ] {
      var stream = BenchChatStream()
      let message = #"data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#
      let usage = """
        data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":1,\
        "prompt_tokens_details":\(details)}}
        """
      _ = try stream.consume(message, elapsed: 0)
      _ = try stream.consume(usage, elapsed: 1)
      let result = try XCTUnwrap(stream.consume("data: [DONE]", elapsed: 1))
      let decoder = JSONDecoder()
      let saved = try decoder.decode([String: JSONValue].self, from: result.response)
      let expected = try decoder.decode([String: JSONValue].self, from: Data(details.utf8))
      guard case .object(let counts) = saved["usage"],
        case .int(let cached) = expected["cached_tokens"]
      else {
        fail("Expected saved usage and a cached token count.")
        return
      }
      expect(counts["prompt_tokens_details"]) == .object(expected)
      expect(result.metrics.cachedTokens) == cached
    }
  }

  func testStreamRejectsErrorsAndMissingTokenCounts() throws {
    var stream = BenchChatStream()
    let error = #"data: {"error":{"message":"out of memory"}}"#
    expect(try stream.consume(error, elapsed: 0)).to(throwError())
    let finish = #"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#
    _ = try stream.consume(finish, elapsed: 1)
    expect(try stream.consume("data: [DONE]", elapsed: 1)).to(throwError())
  }
}
