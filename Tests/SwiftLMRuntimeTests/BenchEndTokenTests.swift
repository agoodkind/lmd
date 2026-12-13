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
      """
    let config = try loadBenchConfig(fromTOMLText: toml)
    let variant = try XCTUnwrap(config.variants.first)
    let chat = try request(XCTUnwrap(config.models.first), variant: variant)
    expect(chat["max_tokens"]) == .int(64)
    expect(chat["ignore_eos"]) == .bool(true)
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
    backend.unload(model)
    expect(try backend.loadIfNeeded(BenchModelSpec(id: "Tiny"))).to(throwError())
  }

  func testReferenceResultsIdentifyEngineAndRejectModelChanges() throws {
    let config = BenchConfig(promptsDir: "/p", resultsDir: "/r", models: [], variants: [])
    let engines: [BrokerBenchBackend.ReferenceEngine] = [.omlx, .splash]
    for engine in engines {
      expect(engine.configuration(for: config).resultsDir) == "/r/\(engine.rawValue)"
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
      var mismatch = BenchChatStream(reference: (engine, "other"))
      expect(try mismatch.consume(answer, elapsed: 0)).to(throwError())
    }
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
