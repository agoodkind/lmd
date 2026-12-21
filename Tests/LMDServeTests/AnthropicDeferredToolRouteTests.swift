//
//  AnthropicDeferredToolRouteTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import BrokerConfigKeys
import Foundation
import Hummingbird
import HummingbirdTesting
import LMDServeSupport
import MLXLMCommon
import Nimble
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMRuntime
import XCTest

@testable import lmd_serve

final class AnthropicDeferredToolRouteTests: XCTestCase {
  private typealias Fields = [String: JSONValue]

  private static let model = "fixture/anthropic-tiny"
  private static let messages = "/v1/messages"
  private static let countTokens = "/v1/messages/count_tokens"
  private static let backendCount = "/v1/chat/completions/count_tokens"
  private static let backendMessages = "/v1/chat/completions"

  func testCountAndMessagesUseTheResolvedDeferredToolAndThinkingControl() async throws {
    let fixture = try makeStubbedChatBroker(modelID: Self.model, framesFor: Self.frames)
    let router = Router()
    registerRoutes(on: router, state: fixture.state)
    try await Application(router: router).test(.router) { client in
      let count = try await Self.post(Self.countTokens, to: client, countOnly: true)
      expect(count.status) == .ok
      expect(try Self.fields(count)) == ["input_tokens": .int(23)]
      let counted = try XCTUnwrap(fixture.host.lastRequest)
      try Self.verifyForwarded(counted, endpoint: Self.backendCount, countOnly: true)

      let completion = try await Self.post(Self.messages, to: client)
      expect(completion.status) == .ok
      try Self.verifyCompletion(completion)
      let generated = try XCTUnwrap(fixture.host.lastRequest)
      try Self.verifyForwarded(generated, endpoint: Self.backendMessages, countOnly: false)
      for endpoint in [Self.countTokens, Self.messages] {
        let error = try await Self.post(
          endpoint, to: client, countOnly: endpoint == Self.countTokens, toolName: "missing")
        expect(error.status) == .badRequest
        expect(try Self.fields(error)) == [
          "type": .string("error"),
          "error": .object([
            "type": .string("invalid_request_error"),
            "message": .string(
              "Declare the referenced tool missing before returning a tool_reference."),
          ]),
        ]
      }
      expect(fixture.host.lastRequest?.requestID) == generated.requestID
    }
  }

  private static func post(
    _ endpoint: String,
    to client: any TestClientProtocol,
    countOnly: Bool = false,
    toolName: String = "read"
  ) async throws -> TestResponse {
    let limit = countOnly ? "" : #""max_tokens":2048,"#
    let body = """
      {"model":"\(model)",\(limit)
       "thinking":{"type":"enabled","budget_tokens":1024,"display":"summarized"},
       "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
       "tools":[
         {"name":"search","input_schema":{"type":"object"}},
         {"name":"read","defer_loading":true,"input_schema":{"type":"object"}},
         {"name":"list","defer_loading":true,"input_schema":{"type":"object"}}],
       "messages":[
         {"role":"user","content":"Find the reader."},
         {"role":"assistant","content":[{"type":"tool_use","id":"lookup","name":"search","input":{}}]},
         {"role":"user","content":[{"type":"tool_result","tool_use_id":"lookup",
           "content":[{"type":"tool_reference","tool_name":"\(toolName)"}]}]}]}
      """
    return try await client.execute(
      uri: endpoint,
      method: .post,
      headers: [.contentType: "application/json"],
      body: ByteBuffer(string: body))
  }

  private static func fields(_ response: TestResponse) throws -> Fields {
    expect(response.headers[.contentType]).to(contain("application/json"))
    return try JSONDecoder().decode(Fields.self, from: Data(buffer: response.body))
  }

  private static func verifyForwarded(
    _ request: BackendRequest, endpoint: String, countOnly: Bool
  ) throws {
    expect(request.endpointPath) == endpoint
    expect(request.stream) == false
    let body = try JSONDecoder().decode(Fields.self, from: request.openAIBody)
    expect(body["enable_thinking"]) == .bool(true)
    expect(body["thinking_budget"]) == .int(1_024)
    expect(body["reasoning_effort"]) == .string("high")
    expect(body["parallel_tool_calls"]) == .bool(false)
    if countOnly {
      expect(body["max_tokens"] == nil) == true
    } else {
      expect(body["max_tokens"]) == .int(2_048)
    }
    guard case .array(let tools) = body["tools"], case .array(let messages) = body["messages"]
    else {
      fail("Expected the broker to forward tools and message history.")
      return
    }
    let names = tools.compactMap { tool -> JSONValue? in
      guard case .object(let wrapper) = tool,
        case .object(let function) = wrapper["function"]
      else { return nil }
      return function["name"]
    }
    expect(names) == [.string("search"), .string("read")]
    expect(messages.last)
      == .object([
        "role": .string("tool"), "tool_call_id": .string("lookup"),
        "content": .string("\nAvailable tool: read\n"),
      ])
  }

  private static func verifyCompletion(_ response: TestResponse) throws {
    let body = try fields(response)
    expect(body["type"]) == .string("message")
    expect(body["model"]) == .string(model)
    expect(body["role"]) == .string("assistant")
    expect(body["stop_reason"]) == .string("tool_use")
    expect(body["usage"])
      == .object([
        "input_tokens": .int(20), "cache_read_input_tokens": .int(3), "output_tokens": .int(7),
        "output_tokens_details": .object(["thinking_tokens": .int(2)]),
      ])
    expect(body["content"])
      == .array([
        .object([
          "type": .string("thinking"), "thinking": .string("inspect"), "signature": .string(""),
        ]),
        .object([
          "type": .string("tool_use"), "id": .string("read-call"), "name": .string("read"),
          "input": .object(["file_id": .int(1)]),
        ]),
      ])
  }

  private static func frames(_ request: BackendRequest) -> [BackendFrame] {
    let completion = #"""
      {"id":"answer","choices":[{"finish_reason":"tool_calls","message":{
        "reasoning_content":"inspect","tool_calls":[{"id":"read-call",
        "function":{"name":"read","arguments":"{\"file_id\":1}"}}]}}],
       "usage":{"prompt_tokens":23,"completion_tokens":7,
         "prompt_tokens_details":{"cached_tokens":3},
         "completion_tokens_details":{"reasoning_tokens":2}}}
      """#
    let payload = request.endpointPath == backendCount ? #"{"input_tokens":23}"# : completion
    return [
      .responseStarted(
        requestID: request.requestID, statusCode: 200, contentType: "application/json"),
      .chunk(requestID: request.requestID, data: Data(payload.utf8)),
      .done(requestID: request.requestID),
    ]
  }
}

// MARK: - XCTestCase

extension XCTestCase {
  func makeStubbedChatBroker(
    modelID: String,
    framesFor: @escaping @Sendable (BackendRequest) -> [BackendFrame]
  ) throws -> (state: BrokerState, host: FakeModelServer) {
    let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
    let directory = root.appendingPathComponent(modelID)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let metadata = Data(
      """
      {"model_type":"qwen2","hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,
       "num_key_value_heads":1,"vocab_size":32,"intermediate_size":32,"dtype":"float16"}
      """.utf8)
    try metadata.write(to: directory.appending(component: "config.json"))
    try Data([0]).write(to: directory.appending(component: "model.safetensors"))
    let catalog = ModelCatalog.Index(catalog: ModelCatalog(roots: [root.path]))
    let descriptor = try XCTUnwrap(catalog.find(id: modelID))
    let host = FakeModelServer(
      modelID: descriptor.id, sizeBytes: descriptor.sizeBytes, framesFor: framesFor)
    let contextLength = 4_096
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: metadata, modelBytes: descriptor.sizeBytes, contextLength: contextLength)
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: { MemoryReading(availableBytes: .max, underPressure: false) },
      automaticChatEstimate: { _ in estimate },
      spawner: { _, _, _ in host })
    let environment = defaultBrokerEnvironment(overrides: [.dataDir: root.path])
    let config = try BrokerConfig(source: EnvironmentConfigSource(environment: environment))
    let state = try BrokerState(
      catalog: catalog,
      router: router,
      config: config,
      aliasStore: LoadedAliasStore(),
      pendingSpawns: PendingSpawns(),
      hostServers: HostServerStore())
    return (state, host)
  }
}
