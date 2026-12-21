//
//  ResponsesStructuredRouteTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Hummingbird
import HummingbirdTesting
import MLXLMCommon
import Nimble
import SwiftLMHostProtocol
import XCTest

@testable import lmd_serve

final class ResponsesStructuredRouteTests: XCTestCase {
  private typealias Fields = [String: JSONValue]

  private enum FixtureFailure: Error {
    case missingOutput
  }

  private static let model = "fixture/responses-tiny"
  private static let endpoint = "/v1/responses"
  private static let callID = "status-call"
  private static let result = #"{"status":"ready"}"#
  private static let schema: JSONValue = .object([
    "type": .string("object"),
    "properties": .object(["status": .object(["const": .string("ready")])]),
    "required": .array([.string("status")]),
    "additionalProperties": .bool(false),
  ])

  func testStoredToolResultSupportsSchemaWithReasoningDisabled() async throws {
    let fixture = try makeStubbedChatBroker(modelID: Self.model, framesFor: Self.frames)
    let router = Router()
    registerRoutes(on: router, state: fixture.state)
    try await Application(router: router).test(.router) { client in
      let firstReply = try await Self.post(Self.initial, to: client)
      expect(firstReply.status) == .ok
      let previous = try Self.fields(firstReply)
      guard case .string(let responseID) = previous["id"] else {
        return fail("Expected a stored Responses ID.")
      }
      let call = try Self.firstOutput(previous)
      expect(call["type"]) == .string("function_call")
      expect(call["call_id"]) == .string(Self.callID)
      let sent = try XCTUnwrap(fixture.host.lastRequest)

      let invalid = try await Self.post(Self.followUp(responseID, effort: "high"), to: client)
      expect(invalid.status) == .badRequest
      let error = try Self.fields(invalid)
      guard case .object(let detail) = error["error"] else {
        return fail("Expected a structured output validation error.")
      }
      expect(detail["type"]) == .string("invalid_request_error")
      expect(detail["message"]) == .string("SwiftLM cannot combine guided JSON and thinking.")
      expect(fixture.host.lastRequest?.requestID) == sent.requestID

      let completed = try await Self.post(Self.followUp(responseID, effort: "none"), to: client)
      expect(completed.status) == .ok
      let response = try Self.fields(completed)
      expect(response["previous_response_id"]) == .string(responseID)
      expect(response["status"]) == .string("completed")
      let message = try Self.firstOutput(response)
      expect(message["type"]) == .string("message")
      guard case .array(let parts) = message["content"], case .object(let text) = parts.first else {
        return fail("Expected structured text in the response.")
      }
      expect(text["type"]) == .string("output_text")
      expect(text["text"]) == .string(Self.result)
      try Self.verifyForwarded(XCTUnwrap(fixture.host.lastRequest))
    }
  }

  private static let initial: Fields = [
    "model": .string(model), "input": .string("Read the status."),
    "tools": .array([
      .object([
        "type": .string("function"), "name": .string("read_status"),
        "parameters": .object(["type": .string("object")]),
      ])
    ]),
  ]

  private static func followUp(_ id: String, effort: String) -> Fields {
    [
      "previous_response_id": .string(id),
      "input": .array([
        .object([
          "type": .string("function_call_output"), "call_id": .string(callID),
          "output": .string(result),
        ])
      ]),
      "tool_choice": .string("none"),
      "reasoning": .object(["effort": .string(effort)]),
      "text": .object([
        "format": .object([
          "type": .string("json_schema"), "name": .string("status"),
          "strict": .bool(true), "schema": schema,
        ])
      ]),
    ]
  }

  private static func post(_ input: Fields, to client: any TestClientProtocol) async throws
    -> TestResponse
  {
    try await client.execute(
      uri: endpoint,
      method: .post,
      headers: [.contentType: "application/json"],
      body: ByteBuffer(data: JSONEncoder().encode(input)))
  }

  private static func fields(_ response: TestResponse) throws -> Fields {
    try JSONDecoder().decode(Fields.self, from: Data(buffer: response.body))
  }

  private static func firstOutput(_ body: Fields) throws -> Fields {
    guard case .array(let output) = body["output"], case .object(let item) = output.first else {
      fail("Expected a Responses output item.")
      throw FixtureFailure.missingOutput
    }
    return item
  }

  private static func verifyForwarded(_ request: BackendRequest) throws {
    expect(request.endpointPath) == "/v1/chat/completions"
    expect(request.stream) == false
    let body = try JSONDecoder().decode(Fields.self, from: request.openAIBody)
    expect(body["enable_thinking"]) == .bool(false)
    expect(body["tool_choice"]) == .string("none")
    expect(body["response_format"])
      == .object([
        "type": .string("json_schema"),
        "json_schema": .object([
          "name": .string("status"), "strict": .bool(true), "schema": schema,
        ]),
      ])
    guard case .array(let messages) = body["messages"],
      case .object(let assistant) = messages.dropLast().last,
      case .array(let calls) = assistant["tool_calls"],
      case .object(let call) = calls.first
    else {
      fail("Expected a stored call before its tool result.")
      return
    }
    expect(call["id"]) == .string(callID)
    expect(messages.last)
      == .object([
        "role": .string("tool"), "tool_call_id": .string(callID), "content": .string(result),
      ])
  }

  private static func frames(_ request: BackendRequest) -> [BackendFrame] {
    let first = #"""
      {"id":"lookup","choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[
        {"id":"status-call","function":{"name":"read_status","arguments":"{}"}}]}}],
       "usage":{"prompt_tokens":5,"completion_tokens":7}}
      """#
    let next = #"""
      {"id":"reply","choices":[{"finish_reason":"stop",
        "message":{"content":"{\"status\":\"ready\"}"}}],
       "usage":{"prompt_tokens":11,"completion_tokens":5}}
      """#
    let payload = String(bytes: request.openAIBody, encoding: .utf8)
    let schemaRequest = payload?.contains(#""response_format""#) == true
    return [
      .responseStarted(
        requestID: request.requestID, statusCode: 200, contentType: "application/json"),
      .chunk(requestID: request.requestID, data: Data((schemaRequest ? next : first).utf8)),
      .done(requestID: request.requestID),
    ]
  }
}
