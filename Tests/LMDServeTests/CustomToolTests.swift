//
//  CustomToolTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class CustomToolTests: XCTestCase {
  private typealias Fields = OpenAIResponses.Fields
  private typealias Failure = OpenAIResponses.Failure

  private let tool = """
    {"type":"custom","name":"edit","description":"Edit a file.",
     "format":{"type":"grammar","syntax":"lark","definition":"start: WORD"}}
    """

  private func firstFunction(_ body: Fields) throws -> Fields {
    guard case .array(let tools) = body["tools"], case .object(let tool) = tools.first,
      case .object(let function) = tool["function"]
    else { throw Failure.backend }
    return function
  }

  private func item(_ response: BackendChatResult) throws -> Fields {
    guard case .buffered(200, _, let data) = response else { throw Failure.backend }
    let body = try JSONDecoder().decode(Fields.self, from: data)
    guard case .array(let items) = body["output"], case .object(let first) = items.first
    else { throw Failure.backend }
    return first
  }

  private func checkHistory(_ request: OpenAIResponses.Prepared, name: String) throws {
    let body = try JSONDecoder().decode(Fields.self, from: request.chatBody)
    guard case .array(let history) = body["messages"],
      case .object(let assistant) = history.dropLast().last,
      case .array(let calls) = assistant["tool_calls"], case .object(let call) = calls.first,
      case .object(let function) = call["function"], case .string(let args) = function["arguments"]
    else { throw Failure.backend }
    expect(function["name"]) == .string(name)
    let inputs = try JSONDecoder().decode([String: String].self, from: Data(args.utf8))
    expect(inputs) == ["input": "one\n\"two\""]
    expect(call["id"]) == .string("c")
    expect(call["namespace"]) == nil
    expect(history.last)
      == .object([
        "role": .string("tool"), "tool_call_id": .string("c"), "content": .string("ok"),
      ])
  }

  func testCustomToolRestoresItsNameAndReplaysAcrossNamespaceCollisions() async throws {
    let storage = OpenAIResponses()
    let namespace = #"{"type":"namespace","name":"ops","tools":[\#(tool)]}"#
    let request = """
      {"model":"tiny","input":"Q","tools":[\(namespace),{"type":"function","name":"ops__edit"}],
       "tool_choice":{"type":"custom","namespace":"ops","name":"edit"}}
      """
    let prepared = try await storage.prepare(Data(request.utf8))
    let body = try JSONDecoder().decode(Fields.self, from: prepared.chatBody)
    let function = try firstFunction(body)
    guard case .string(let alias) = function["name"],
      case .object(let parameters) = function["parameters"],
      case .object(let properties) = parameters["properties"],
      case .object(let input) = properties["input"], case .string(let format) = input["description"]
    else { throw Failure.backend }
    expect(alias) != "ops__edit"
    expect(function["description"]) == .string("Edit a file.")
    expect(input["type"]) == .string("string")
    expect(properties.count) == 1
    expect(format).to(contain("start: WORD"))
    expect(parameters["required"]) == .array([.string("input")])
    expect(parameters["additionalProperties"]) == .bool(false)
    expect(body["tool_choice"])
      == .object(["type": .string("function"), "function": .object(["name": .string(alias)])])
    let response = #"""
      {"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[
        {"id":"c","function":{"name":"\#(alias)","arguments":"{\"input\":\"one\\n\\\"two\\\"\"}"}}
      ]}}]}
      """#
    let backend = BackendChatResult.buffered(
      statusCode: 200, contentType: "application/json", body: Data(response.utf8))
    let result = try item(await storage.response(backend, for: prepared))
    expect(result["name"]) == .string("edit")
    expect(result["namespace"]) == .string("ops")
    expect(result["type"]) == .string("custom_tool_call")
    expect(result["input"]) == .string("one\n\"two\"")
    expect(result["arguments"]) == nil
    expect(result["call_id"]) == .string("c")
    let output = #"{"type":"custom_tool_call_output","call_id":"c","output":"ok"}"#
    let followUp = """
      {"previous_response_id":"\(prepared.id)","tools":[\(namespace)],"input":[\(output)]}
      """
    let next = try await storage.prepare(Data(followUp.utf8))
    try checkHistory(next, name: "ops__edit")
    let replay = #"""
      {"model":"tiny","tools":[\#(namespace)],"input":[
        {"type":"custom_tool_call","call_id":"c","namespace":"ops","name":"edit","input":"one\n\"two\""},
        \#(output)]}
      """#
    try checkHistory(await storage.prepare(Data(replay.utf8)), name: "ops__edit")
  }

  func testPlainTextToolStreamsOneInputAfterSplitArguments() async throws {
    let storage = OpenAIResponses()
    let input = """
      {"model":"tiny","stream":true,"input":"Q","tools":[
        {"type":"custom","name":"write","format":{"type":"text"}}],
       "tool_choice":{"type":"custom","name":"write"}}
      """
    let request = try await storage.prepare(Data(input.utf8))
    let body = try JSONDecoder().decode(Fields.self, from: request.chatBody)
    let function = try firstFunction(body)
    guard case .object(let parameters) = function["parameters"],
      case .object(let properties) = parameters["properties"],
      case .object(let field) = properties["input"], case .string(let format) = field["description"]
    else { throw Failure.backend }
    expect(format).to(contain("plain text"))
    let source = #"""
      data: {"choices":[{"delta":{"tool_calls":[{"id":"c","function":{"name":"write","arguments":"{\"input\":"}}]}}]}

      data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"\"猫\\nline\"}"}}]}}]}

      data: {"choices":[{"finish_reason":"tool_calls"}]}


      """#
    let events = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      sink.yield(.rawBytes(Data(source.utf8)))
      sink.finish()
    }
    let backend = BackendChatResult.streaming(
      statusCode: 200,
      contentType: "text/event-stream",
      events: events,
      appendDoneFrame: false,
      lifetimeToken: nil)
    let result = await storage.response(backend, for: request)
    guard case .streaming(_, _, let stream, false, _) = result
    else { throw Failure.backend }
    var frames: [Fields] = []
    for try await event in stream {
      guard case .rawBytes(let data) = event, let text = String(data: data, encoding: .utf8),
        let payload = text.components(separatedBy: "data: ").last
      else { throw Failure.backend }
      frames.append(try JSONDecoder().decode(Fields.self, from: Data(payload.utf8)))
    }
    expect(frames.compactMap { $0["type"] })
      == [
        .string("response.created"), .string("response.in_progress"),
        .string("response.output_item.added"), .string("response.custom_tool_call_input.delta"),
        .string("response.custom_tool_call_input.done"), .string("response.output_item.done"),
        .string("response.completed"),
      ]
    let saved = try item(await storage.retrieve(request.id))
    expect(saved["input"]) == .string("猫\nline")
    let delta = frames.first { $0["type"] == .string("response.custom_tool_call_input.delta") }
    let done = frames.first { $0["type"] == .string("response.custom_tool_call_input.done") }
    expect(delta?["delta"]) == saved["input"]
    expect(done?["input"]) == saved["input"]
    expect(done?["item_id"]) == saved["id"]
    expect(frames.dropLast().last?["item"]) == .object(saved)
  }

  func testRejectsInvalidGrammarChoiceAndInput() async throws {
    let storage = OpenAIResponses()
    for fields in [
      #""input":"Q","tools":[{"type":"custom","name":"edit","format":{"type":"grammar"}}]"#,
      #""input":"Q","tools":[\#(tool)],"tool_choice":{"type":"custom","name":"unknown"}"#,
      #""input":"Q","tools":[\#(tool)],"tool_choice":{"type":"function","name":"edit"}"#,
      #""input":"Q","tools":[\#(tool),{"type":"function","name":"edit"}]"#,
      #""input":[{"type":"custom_tool_call","call_id":"c","name":"edit","input":1}]"#,
    ] {
      let request = #"{"model":"tiny",\#(fields)}"#
      do {
        _ = try await storage.prepare(Data(request.utf8))
        fail("The adapter accepted an invalid custom tool request.")
      } catch Failure.invalid(let message) {
        guard !message.isEmpty else { throw Failure.backend }
      }
    }
  }
}
