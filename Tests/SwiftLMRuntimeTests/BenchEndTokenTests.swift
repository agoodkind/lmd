//
//  BenchEndTokenTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class BenchEndTokenTests: XCTestCase {
  private typealias Fields = [String: JSONValue]

  private func request(_ model: BenchModelSpec, variant: BenchVariant) throws -> Fields {
    let backend = BrokerBenchBackend()
    let chat = try backend.chatRequest(
      model: model, variant: variant, systemPrompt: "system", userContent: "prompt", timeout: 1)
    expect(chat.url?.path) == "/v1/chat/completions"
    let data = try XCTUnwrap(chat.httpBody)
    return try JSONDecoder().decode(Fields.self, from: data)
  }

  func testOnlySelectedVariantsRequestAnEndTokenPolicy() throws {
    let json = """
      {"prompts_dir":"/p","results_dir":"/r","models":[{"id":"tiny","max_tokens_override":32}],
       "variants":[
         {"name":"fixed","prompt_glob":"*.txt","ignore_eos":true,"thinking":true},
         {"name":"normal","prompt_glob":"*.txt","ignore_eos":false},
         {"name":"original","prompt_glob":"*.txt"}
       ]}
      """
    let config = try loadBenchConfig(fromJSON: Data(json.utf8))
    let model = try XCTUnwrap(config.models.first)
    let requests = try config.variants.map { try request(model, variant: $0) }
    expect(requests.map { $0["ignore_eos"] }) == [.bool(true), .bool(false), nil]
    expect(requests.first?["max_tokens"]) == .int(32)
    expect(requests.first?["enable_thinking"]) == .bool(true)
    expect(requests.first?["stream_options"]) == .object(["include_usage": .bool(true)])
    let paths = config.variants.map { variant in
      BenchCell(model: model, variant: variant, promptFilename: "example.txt")
        .resultPath(under: config.resultsDir)
    }
    expect(Set(paths).count) == config.variants.count
    expect(paths.last) == "/r/tiny/example.json"
    let invalid = json.replacingOccurrences(of: #""ignore_eos":true"#, with: #""ignore_eos":1"#)
    expect(try loadBenchConfig(fromJSON: Data(invalid.utf8))).to(throwError())
  }

  func testColdTrialsIsolateEachRequestAndRequireAReportedCacheMiss() throws {
    let json = """
      {"prompts_dir":"/p","results_dir":"/r","models":[{"id":"tiny"}],
       "variants":[{"name":"cold","prompt_glob":"*.txt","cold_prompt_cache":true}]}
      """
    let config = try loadBenchConfig(fromJSON: Data(json.utf8))
    let model = try XCTUnwrap(config.models.first)
    let variant = try XCTUnwrap(config.variants.first)
    let first = try request(model, variant: variant)
    let second = try request(model, variant: variant)
    let salt = try XCTUnwrap(first["cache_salt"])
    let next = try XCTUnwrap(second["cache_salt"])
    expect(salt) != next
    let normal = try request(model, variant: BenchVariant(name: "normal", promptGlob: "*"))
    expect(normal["cache_salt"]) == nil

    func finish(_ details: String) throws -> Int? {
      var stream = BenchChatStream(coldPromptCache: true)
      let reply = #"data: {"choices":[{"delta":{"content":"A"},"finish_reason":"stop"}]}"#
      let usage = """
        data: {"usage":{"prompt_tokens":2,"completion_tokens":1,"prompt_tokens_details":\(details)}}
        """
      _ = try stream.consume(reply, elapsed: 0)
      _ = try stream.consume(usage, elapsed: 1)
      return try stream.consume("data: [DONE]", elapsed: 1)?.metrics.cachedTokens
    }
    expect(try finish(#"{"cached_tokens":0}"#)) == 0
    expect(try finish(#"{"cached_tokens":1}"#)).to(throwError())
    expect(try finish("{}")).to(throwError())
  }

  func testChatSendsExplicitSamplingAndThinkingWithoutInventingDefaults() throws {
    let model = BenchModelSpec(id: "tiny")
    let variant = BenchVariant(
      name: "greedy",
      promptGlob: "*",
      thinking: false,
      temperature: 0,
      topP: 0.75,
      topK: 12,
      seed: 0)
    let chat = try request(model, variant: variant)
    expect(chat["enable_thinking"]) == .bool(false)
    expect(chat["temperature"]) == .int(0)
    expect(chat["top_p"]) == .double(0.75)
    expect(chat["top_k"]) == .int(12)
    expect(chat["seed"]) == .int(0)
    let inherited = try request(model, variant: BenchVariant(name: "plain", promptGlob: "*"))
    for field in ["temperature", "top_p", "top_k", "seed"] {
      expect(inherited[field]) == nil
    }
    expect(BrokerBenchBackend().session.configuration.httpMaximumConnectionsPerHost) >= 8
  }

  func testPreloadOnlyOverridesAnExplicitContext() throws {
    let model = BenchModelSpec(id: "tiny")
    let original = try BrokerBenchBackend.preloadBody(model)
    let decoder = JSONDecoder()
    expect(try decoder.decode(Fields.self, from: original)) == ["model": .string("tiny")]
    let bounded = BenchModelSpec(id: "tiny", contextSize: 4_096)
    let request = try BrokerBenchBackend.preloadBody(bounded)
    expect(try decoder.decode(Fields.self, from: request)) == [
      "model": .string("tiny"), "context_length": .int(4_096), "echo_load_config": .bool(true),
    ]
  }

  func testTOMLUsesTheSameBooleanRequestField() throws {
    let toml = """
      prompts_dir = "/p"
      results_dir = "/r"
      [[models]]
      id = "tiny"
      [[variants]]
      name = "fixed"
      prompt_glob = "*.txt"
      max_tokens = 64
      ignore_eos = true
      cold_prompt_cache = true
      temperature = 0
      normalize_greedy = true
      """
    let config = try loadBenchConfig(fromTOMLText: toml)
    let variant = try XCTUnwrap(config.variants.first)
    let chat = try request(XCTUnwrap(config.models.first), variant: variant)
    expect(chat["max_tokens"]) == .int(64)
    expect(chat["ignore_eos"]) == .bool(true)
    expect(chat["normalize_greedy"]) == .bool(true)
    expect(chat["cache_salt"]) != nil
    let invalid = toml.replacingOccurrences(of: "true", with: #""true""#)
    expect(try loadBenchConfig(fromTOMLText: invalid)).to(throwError())
  }

  private final class CatalogProtocol: URLProtocol, @unchecked Sendable {
    override static func canInit(with _: URLRequest) -> Bool { true }

    override static func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
      guard let url = request.url, url.absoluteString == "http://127.0.0.1:8080/v1/models",
        request.httpMethod == "GET",
        let response = HTTPURLResponse(
          url: url, statusCode: 200, httpVersion: nil, headerFields: nil)
      else {
        XCTFail("The reference server only accepts a catalog request during model setup.")
        client?.urlProtocol(self, didFailWithError: URLError(.badURL))
        return
      }
      client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
      client?.urlProtocol(self, didLoad: Data(#"{"data":[{"id":"tiny"}]}"#.utf8))
      client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {
      // startLoading completes synchronously.
    }
  }

  func testReferenceServerChecksExactModelWithoutManagingIt() async throws {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [CatalogProtocol.self]
    let session = URLSession(configuration: configuration)
    defer { session.invalidateAndCancel() }
    let backend = try await BrokerBenchBackend(reference: .omlx, port: 8_080, session: session)
    let model = BenchModelSpec(id: "tiny")
    try backend.loadIfNeeded(model)
    let variant = BenchVariant(
      name: "cold", promptGlob: "*", promptCache: .cold, temperature: 0, greedy: .normalized)
    let chat = try backend.chatRequest(
      model: model, variant: variant, systemPrompt: "", userContent: "A", timeout: 1)
    let fields = try JSONDecoder().decode(Fields.self, from: XCTUnwrap(chat.httpBody))
    expect(fields["cache_salt"]) == nil
    expect(fields["normalize_greedy"]) == nil
    expect(chat.value(forHTTPHeaderField: "X-oMLX-Cache-Store")) == "off"
    let standard = try backend.chatRequest(
      model: model,
      variant: BenchVariant(name: "normal", promptGlob: "*"),
      systemPrompt: "",
      userContent: "A",
      timeout: 1)
    expect(standard.value(forHTTPHeaderField: "X-oMLX-Cache-Store")) == nil
    backend.unload(model)
    expect(try backend.loadIfNeeded(BenchModelSpec(id: "Tiny"))).to(throwError())
  }

  func testReferenceResultsIdentifyEngineAndRejectModelChanges() throws {
    let config = BenchConfig(
      promptsDir: "/p",
      resultsDir: "/r",
      models: [],
      variants: [],
      warmupBatches: 1,
      measuredBatches: 5,
      sustainedSeconds: 60)
    let engines: [BrokerBenchBackend.ReferenceEngine] = [.omlx, .splash]
    for engine in engines {
      let reference = engine.configuration(for: config)
      expect(reference.resultsDir) == "/r/\(engine.rawValue)"
      expect(reference.warmupBatches) == 1
      expect(reference.measuredBatches) == 5
      expect(reference.sustainedSeconds) == 60
      var stream = BenchChatStream(reference: (engine, "tiny"))
      let answer =
        #"data: {"model":"tiny","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#
      let counts = #"data: {"usage":{"prompt_tokens":2,"completion_tokens":1}}"#
      _ = try stream.consume(answer, elapsed: 0)
      _ = try stream.consume(counts, elapsed: 1)
      let result = try XCTUnwrap(stream.consume("data: [DONE]", elapsed: 1))
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let report = try decoder.decode(BenchChatStream.Envelope.self, from: result.response)
      expect(report.benchmark?.engine) == engine
      expect(report.benchmark?.loadTimeSeconds) == nil
      expect(report.benchmark?.loadConfig) == nil
      var mismatch = BenchChatStream(reference: (engine, "other"))
      expect(try mismatch.consume(answer, elapsed: 0)).to(throwError())
    }
  }

  private final class PreloadProtocol: URLProtocol, @unchecked Sendable {
    override static func canInit(with _: URLRequest) -> Bool { true }

    override static func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
      guard let url = request.url,
        let response = HTTPURLResponse(
          url: url, statusCode: 200, httpVersion: nil, headerFields: nil)
      else {
        client?.urlProtocol(self, didFailWithError: URLError(.badURL))
        return
      }
      let body: String
      switch url.path {
      case "/swiftlmd/preload":
        body = #"{"instance_id":"tiny","load_time_seconds":0.25}"#
      case "/swiftlmd/loaded":
        body = """
          {"models":[
            {"model_id":"another","load_config":{"context_length":128}},
            {"model_id":"/models/fixture/tiny","catalog_id":"tiny",
             "load_config":{"context_length":512,"chat":{"parallel":8}}}
          ]}
          """
      case "/v1/chat/completions":
        body = """
          data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}

          data: {"usage":{"prompt_tokens":2,"completion_tokens":1,"dflash":\
          {"proposed_tokens":3,"accepted_tokens":1,"verify_cycles":1,"verify_ms":2,\
          "draft_ms":0.5,"replay_ms":0.125,"elapsed_ms":4}}}

          data: [DONE]

          """
      default:
        client?.urlProtocol(self, didFailWithError: URLError(.unsupportedURL))
        return
      }
      client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
      client?.urlProtocol(self, didLoad: Data(body.utf8))
      client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {
      // Each response completes synchronously.
    }
  }

  func testReportIncludesResidentSettingsAndObservedPreloadTime() async throws {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [PreloadProtocol.self]
    let session = URLSession(configuration: config)
    defer { session.invalidateAndCancel() }
    let backend = BrokerBenchBackend(session: session)
    let model = BenchModelSpec(id: "tiny")
    try backend.loadIfNeeded(model)
    let result = try await backend.runMeasuredChat(
      model: model,
      variant: BenchVariant(name: "seeded", promptGlob: "*", seed: 42),
      systemPrompt: "system",
      userContent: "prompt",
      timeout: 1)
    expect(result.metrics.dflash?.draftMs) == 0.5
    expect(result.metrics.dflash?.replayMs) == 0.125
    let output = try JSONDecoder().decode(Fields.self, from: result.response)
    guard case .object(let report) = output["benchmark"] else {
      fail("The benchmark report omitted the model settings.")
      return
    }
    expect(report["load_time_seconds"]) == .double(0.25)
    expect(report["load_config"])
      == .object([
        "context_length": .int(512), "chat": .object(["parallel": .int(8)]),
      ])
    expect(report["requested_sampling"])
      == .object([
        "enable_thinking": .bool(false), "seed": .int(42),
      ])
    let different = BenchModelSpec(id: model.id, contextSize: 1_024)
    expect(try backend.loadIfNeeded(different)).to(throwError())
  }

  func testReportSeparatesRequestedPolicyFromMeasuredTokens() throws {
    var stream = BenchChatStream(endToken: .ignore)
    let answer = #"data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#
    let counts = #"data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}"#
    _ = try stream.consume(answer, elapsed: 0)
    _ = try stream.consume(counts, elapsed: 1)
    let result = try XCTUnwrap(stream.consume("data: [DONE]", elapsed: 1))
    let json = try JSONDecoder().decode(Fields.self, from: result.response)
    guard case .object(let report) = json["benchmark"] else {
      fail("Expected a benchmark report.")
      return
    }
    expect(report["requested_ignore_eos"]) == .bool(true)
    expect(report["completion_tokens"]) == .int(1)
  }
}

// MARK: - Greedy selection

extension BenchEndTokenTests {
  func testNormalizedGreedyRequiresZeroTemperatureAndSeparatesExistingResults() throws {
    let json = """
      {"prompts_dir":"/p","results_dir":"/r","models":[{"id":"tiny"}],
       "variants":[{"name":"same","prompt_glob":"*","temperature":0,"normalize_greedy":true},
                   {"name":"same","prompt_glob":"*","temperature":0}]}
      """
    let config = try loadBenchConfig(fromJSON: Data(json.utf8))
    let model = try XCTUnwrap(config.models.first)
    let requests = try config.variants.map { try request(model, variant: $0) }
    expect(requests.map { $0["normalize_greedy"] }) == [.bool(true), nil]
    let paths = config.variants.map { variant in
      BenchCell(model: model, variant: variant, promptFilename: "test.txt").resultPath(under: "/r")
    }
    expect(paths) == ["/r/normalized/tiny/test.json", "/r/tiny/test.json"]
    let sampled = json.replacingOccurrences(of: #""temperature":0"#, with: #""temperature":1"#)
    expect(try loadBenchConfig(fromJSON: Data(sampled.utf8))).to(throwError())
  }
}
