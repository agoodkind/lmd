//
//  AnthropicReasoningTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class AnthropicReasoningTests: XCTestCase {
  private typealias Fields = AnthropicMessages.Fields

  private let key = ResponseReasoning.ephemeralKey()

  private func prepare(
    _ options: String, countOnly: Bool = false
  ) throws -> AnthropicMessages.Prepared {
    let input = """
      {"model":"tiny","max_tokens":2048,"messages":[{"role":"user","content":"Hello"}],
       \(options)}
      """
    return try AnthropicMessages.prepare(
      Data(input.utf8), countOnly: countOnly, reasoningKey: key)
  }

  private func replay(
    _ signature: String, countOnly: Bool, visible: String = ""
  ) throws -> AnthropicMessages.Fields {
    let input: Fields = [
      "model": .string("tiny"), "max_tokens": .int(64),
      "messages": .array([
        .object([
          "role": .string("assistant"),
          "content": .array([
            .object([
              "type": .string("thinking"), "signature": .string(signature),
              "thinking": .string(visible),
            ]),
            .object(["type": .string("text"), "text": .string("answer")]),
          ]),
        ])
      ]),
    ]
    let prepared = try AnthropicMessages.prepare(
      JSONEncoder().encode(input), countOnly: countOnly, reasoningKey: key)
    let body = try JSONDecoder().decode(Fields.self, from: prepared.chatBody)
    guard case .array(let messages) = body["messages"], case .object(let first) = messages.first
    else { throw AnthropicMessages.Invalid("Expected an assistant message.") }
    return first
  }

  private func checkReplay(_ signature: String, visible: String = "") throws {
    for countOnly in [true, false] {
      let message = try replay(signature, countOnly: countOnly, visible: visible)
      expect(message["role"]) == .string("assistant")
      expect(message["content"])
        == .array([
          .object(["type": .string("text"), "text": .string("<think>\nprivate text\n</think>\n")]),
          .object(["type": .string("text"), "text": .string("answer")]),
        ])
    }
  }

  func testThinkingModesAndExplicitBudgetPreserveRequestOptions() throws {
    func translate(_ thinking: String) throws -> Fields {
      let input = """
        {"model":"tiny","messages":[{"role":"user","content":"Hi"}],"max_tokens":2048,
         "thinking":\(thinking),"cache_salt":"tenant","tool_choice":{"type":"none"}}
        """
      let data = try AnthropicMessages.chatBody(Data(input.utf8), countOnly: false)
      return try JSONDecoder().decode(Fields.self, from: data)
    }
    let enabled = try translate(#"{"type":"enabled","budget_tokens":1024}"#)
    expect(enabled["enable_thinking"]) == .bool(true)
    expect(enabled["reasoning_effort"]) == .string("high")
    expect(enabled["thinking_budget"]) == .int(1_024)
    expect(enabled["tool_choice"]) == .string("none")
    expect(enabled["cache_salt"]) == .string("tenant")
    let adaptive = try translate(#"{"type":"adaptive"}"#)
    expect(adaptive["enable_thinking"]) == .bool(true)
    expect(adaptive["reasoning_effort"]) == .string("high")
    expect(adaptive["thinking_budget"]) == nil
    let disabled = try translate(#"{"type":"disabled"}"#)
    expect(disabled["enable_thinking"]) == .bool(false)
    expect(try translate(#"{"type":"enabled","budget_tokens":1}"#)).to(throwError())
    expect(try translate(#"{"type":"adaptive","display":"unknown"}"#)).to(throwError())
  }

  func testHiddenThinkingReplaysForGenerationAndCounting() throws {
    let completion = """
      {"id":"a","choices":[{"message":{"reasoning_content":"private text","content":"answer"},
       "finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2}}
      """
    for display in ["omitted", "updates"] {
      let request = try prepare(#""thinking":{"type":"adaptive","display":"\#(display)"}"#)
      let result = request.response(
        .buffered(statusCode: 200, contentType: "application/json", body: Data(completion.utf8)))
      guard case .buffered(200, _, let bytes) = result else {
        throw AnthropicMessages.Invalid("Expected a buffered message.")
      }
      let body = try JSONDecoder().decode(Fields.self, from: bytes)
      guard case .array(let blocks) = body["content"], case .object(let first) = blocks.first,
        case .string(let signature) = first["signature"]
      else { throw AnthropicMessages.Invalid("Expected a thinking signature.") }
      expect(first["type"]) == .string("thinking")
      expect(first["thinking"]) == .string("")
      expect(blocks.last) == .object(["type": .string("text"), "text": .string("answer")])
      expect(bytes.range(of: Data("private text".utf8))) == nil
      try checkReplay(signature)
      let suffix = signature.hasSuffix("AAAA") ? "BBBB" : "AAAA"
      let altered = String(signature.dropLast(4)) + suffix
      expect(try self.replay(altered, countOnly: true)).to(throwError())
    }
  }

  func testOnlyVisibleForeignThinkingSurvivesReplay() throws {
    try checkReplay("another-provider", visible: "private text")
    let other = ResponseReasoning(model: "other", key: key, purpose: .messages)
    let responses = ResponseReasoning(model: "tiny", key: key)
    let rotated = ResponseReasoning(
      model: "tiny", key: ResponseReasoning.ephemeralKey(), purpose: .messages)
    for cipher in [other, responses, rotated] {
      let signature = try cipher.seal("foreign reasoning", id: "item")
      try checkReplay(signature, visible: "private text")
      for countOnly in [true, false] {
        expect(try self.replay(signature, countOnly: countOnly)).to(throwError())
      }
    }
  }

  func testRedactedThinkingKeepsVisibleToolHistoryForGenerationAndCounting() throws {
    let request = """
      {"model":"tiny","max_tokens":8,"messages":[
        {"role":"user","content":"Read"},
        {"role":"assistant","content":[
          {"type":"redacted_thinking","data":"opaque-provider-data"},
          {"type":"text","text":"Checking."},
          {"type":"tool_use","id":"a","name":"read","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"ok"}]}]}
      """
    for countOnly in [true, false] {
      let data = try AnthropicMessages.chatBody(Data(request.utf8), countOnly: countOnly)
      expect(data.range(of: Data("opaque-provider-data".utf8))) == nil
      let body = try JSONDecoder().decode(Fields.self, from: data)
      expect(body["messages"])
        == .array([
          .object(["role": .string("user"), "content": .string("Read")]),
          .object([
            "role": .string("assistant"),
            "content": .array([.object(["type": .string("text"), "text": .string("Checking.")])]),
            "tool_calls": .array([
              .object([
                "id": .string("a"), "type": .string("function"),
                "function": .object(["name": .string("read"), "arguments": .string("{}")]),
              ])
            ]),
          ]),
          .object([
            "role": .string("tool"), "tool_call_id": .string("a"), "content": .string("ok"),
          ]),
        ])
    }
  }

  func testRedactedThinkingRequiresAnAssistantTurnAndNonemptyStringData() throws {
    func translate(_ role: String, _ fields: String, countOnly: Bool) throws -> Fields {
      let request = """
        {"model":"tiny","max_tokens":8,"messages":[
          {"role":"\(role)","content":[{"type":"redacted_thinking"\(fields)}]},
          {"role":"user","content":"Continue"}]}
        """
      let data = try AnthropicMessages.chatBody(Data(request.utf8), countOnly: countOnly)
      return try JSONDecoder().decode(Fields.self, from: data)
    }
    let valid = #","data":"opaque""#
    for countOnly in [true, false] {
      let body = try translate("assistant", valid, countOnly: countOnly)
      expect(body["messages"])
        == .array([
          .object(["role": .string("assistant"), "content": .string("")]),
          .object(["role": .string("user"), "content": .string("Continue")]),
        ])
      for invalid in ["", #","data":null"#, #","data":42"#, #","data":"""#] {
        expect(try translate("assistant", invalid, countOnly: countOnly)).to(throwError())
      }
      for role in ["user", "system"] {
        expect(try translate(role, valid, countOnly: countOnly)).to(throwError())
      }
    }
  }

  func testHiddenStreamEmitsOneSignatureBeforeText() async throws {
    let request = try prepare(
      #""stream":true,"thinking":{"type":"adaptive","display":"updates"}"#)
    let input = """
      data: {"id":"a","choices":[{"delta":{"reasoning_content":"private "}}]}

      data: {"choices":[{"delta":{"reasoning_content":"text","content":"answer"}}]}

      data: {"choices":[{"finish_reason":"stop"}]}


      """
    let events = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      sink.yield(.rawBytes(Data(input.utf8)))
      sink.finish()
    }
    let result = request.response(
      .streaming(
        statusCode: 200,
        contentType: "text/event-stream",
        events: events,
        appendDoneFrame: true,
        lifetimeToken: nil))
    guard case .streaming(_, _, let stream, false, _) = result else {
      throw AnthropicMessages.Invalid("Expected a Messages stream.")
    }
    var deltas: [Fields] = []
    for try await frame in stream {
      guard case .rawBytes(let bytes) = frame else {
        throw AnthropicMessages.Invalid("Expected raw stream bytes.")
      }
      guard let payload = String(data: bytes, encoding: .utf8),
        let data = payload.split(separator: "\n").first(where: { $0.hasPrefix("data: ") })
      else {
        throw AnthropicMessages.Invalid("Expected stream data.")
      }
      let body = try JSONDecoder().decode(Fields.self, from: Data(data.dropFirst(6).utf8))
      if case .object(let block) = body["content_block"], block["type"] == .string("thinking") {
        expect(block["thinking"]) == .string("")
      }
      if body["type"] == .string("content_block_delta"), case .object(let delta) = body["delta"] {
        deltas.append(delta)
      }
    }
    guard case .string(let signature) = deltas.first?["signature"] else {
      throw AnthropicMessages.Invalid("Expected a signature delta.")
    }
    expect(deltas) == [
      ["type": .string("signature_delta"), "signature": .string(signature)],
      ["type": .string("text_delta"), "text": .string("answer")],
    ]
    try checkReplay(signature)
  }

  func testStructuredOutputRequiresThinkingOff() throws {
    let schema = #"{"type":"json_schema","schema":{"type":"object","additionalProperties":false}}"#
    let direct = #""output_format":\#(schema)"#
    let nested = #""output_config":{"format":\#(schema)}"#
    for option in [direct, nested] {
      let prepared = try prepare(option)
      let body = try JSONDecoder().decode(Fields.self, from: prepared.chatBody)
      expect(body["enable_thinking"]) == .bool(false)
      expect(body["response_format"])
        == .object([
          "type": .string("json_schema"),
          "json_schema": .object([
            "name": .string("response"),
            "schema": .object(["type": .string("object"), "additionalProperties": .bool(false)]),
          ]),
        ])
      let thinking = #""thinking":{"type":"adaptive"}"#
      expect(try self.prepare("\(option),\(thinking)")).to(throwError())
      let override = #""chat_template_kwargs":{"enable_thinking":false}"#
      let disabled = try prepare("\(option),\(thinking),\(override)")
      let translated = try JSONDecoder().decode(Fields.self, from: disabled.chatBody)
      expect(translated["reasoning_effort"]) == nil
      expect(translated["enable_thinking"]) == .bool(false)
    }
    expect(try self.prepare("\(direct),\(nested)")).to(throwError())
    expect(try self.prepare(#""output_format":{"type":"json_schema"}"#)).to(throwError())
  }
}
