//
//  AnthropicMessagesTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class AnthropicMessagesTests: XCTestCase {
  private typealias Fields = AnthropicMessages.Fields

  func testInlinePDFRetainsContentOrderForMessagesAndTokenCounts() throws {
    let request = """
      {"model":"tiny","max_tokens":2,"messages":[{"role":"user","content":[
        {"type":"text","text":"Read"},
        {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}},
        {"type":"text","text":"Summarize"}
      ]}]}
      """
    for countOnly in [true, false] {
      let data = try AnthropicMessages.chatBody(Data(request.utf8), countOnly: countOnly)
      let body = try JSONDecoder().decode(Fields.self, from: data)
      guard case .array(let messages) = body["messages"], case .object(let user) = messages.first
      else { throw AnthropicMessages.Invalid("Expected a user message.") }
      expect(user["content"])
        == .array([
          .object(["type": .string("text"), "text": .string("Read")]),
          .object([
            "type": .string("file"),
            "file": .object(["file_data": .string("data:application/pdf;base64,JVBERi0=")]),
          ]),
          .object(["type": .string("text"), "text": .string("Summarize")]),
        ])
    }
  }

  func testDocumentRequiresInlineUserPDFWithoutCitationsOrPasswords() {
    let source = #""source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}"#
    for (role, fields) in [
      ("assistant", source), ("system", source),
      ("user", #""source":{"type":"file","file_id":"f"}"#),
      ("user", #""source":{"type":"url","url":"https://example.org/a.pdf"}"#),
      ("user", #""source":{"type":"base64","media_type":"text/plain","data":"QQ=="}"#),
      ("user", #"\#(source),"citations":{"enabled":true}"#),
      ("user", #"\#(source),"password":"test""#),
    ] {
      let request = """
        {"model":"tiny","messages":[{"role":"\(role)","content":[{"type":"document",\(fields)}]}]}
        """
      expect(try AnthropicMessages.chatBody(Data(request.utf8), countOnly: true)).to(throwError())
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

  func testClaudeCodeSystemBlocksKeepTheirPositionInHistory() throws {
    let request = """
      {"model":"tiny","system":"Start","max_tokens":2,"messages":[
        {"role":"user","content":"Hi"},
        {"role":"system","content":[{"type":"text","text":"Additional instructions"}]}
      ]}
      """
    let data = try AnthropicMessages.chatBody(Data(request.utf8), countOnly: false)
    let fields = try JSONDecoder().decode(Fields.self, from: data)
    expect(fields["messages"])
      == .array([
        .object(["role": .string("system"), "content": .string("Start")]),
        .object(["role": .string("user"), "content": .string("Hi")]),
        .object(["role": .string("system"), "content": .string("Additional instructions")]),
      ])
  }

  func testBufferedThinkingPrecedesAnswer() throws {
    let input = """
      {"id":"a","choices":[{"message":{"reasoning_content":"inspect","content":"yes"},"finish_reason":"stop"}],
       "usage":{"prompt_tokens":1,"completion_tokens":2}}
      """
    let result = AnthropicMessages.response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(input.utf8)),
      model: "tiny")
    guard case .buffered(200, _, let data) = result else {
      throw AnthropicMessages.Invalid("Expected a buffered reply.")
    }
    let output = try JSONDecoder().decode(Fields.self, from: data)
    expect(output["stop_reason"]) == .string("end_turn")
    expect(output["stop_sequence"]) == .null
    expect(output["content"])
      == .array([
        .object([
          "type": .string("thinking"), "thinking": .string("inspect"), "signature": .string(""),
        ]),
        .object(["type": .string("text"), "text": .string("yes")]),
      ])
  }

  func testTokenCountingPreservesToolsAndToolResultsWithoutGenerationOptions() throws {
    let input = """
      {
        "model":"tiny","system":[{"type":"text","text":"Help."}],
        "tools":[{"name":"read","input_schema":{"type":"object"}}],
        "messages":[
          {"role":"user","content":"Read"},
          {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"read","input":{"file_id":1}}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"ok"}]}
        ]
      }
      """
    let data = try AnthropicMessages.chatBody(Data(input.utf8), countOnly: true)
    let body = try JSONDecoder().decode(Fields.self, from: data)
    guard case .array(let messages) = body["messages"],
      case .object(let assistant) = messages.dropFirst(2).first,
      case .array(let calls) = assistant["tool_calls"],
      case .object(let call) = calls.first, case .object(let function) = call["function"]
    else { throw AnthropicMessages.Invalid("Expected the assistant's tool call.") }
    expect(messages.first) == .object(["role": .string("system"), "content": .string("Help.")])
    expect(function["arguments"]) == .string(#"{"file_id":1}"#)
    expect(messages.last)
      == .object([
        "role": .string("tool"), "tool_call_id": .string("a"), "content": .string("ok"),
      ])
    expect(body["tools"]) != nil
    expect(body["stream"]) == nil
    expect(try AnthropicMessages.chatBody(Data(input.utf8), countOnly: false)).to(throwError())
  }

  func testDeferredToolRequiresSearchResultInHistory() throws {
    let search = """
      {"role":"user","content":[{"type":"tool_result","tool_use_id":"s",
        "content":[{"type":"tool_reference","tool_name":"read"}]}]}
      """
    let first = #"{"role":"user","content":"Find a tool"}"#
    for countOnly in [true, false] {
      for (history, expected) in [(first, 0), (first + "," + search, 1)] {
        let request = """
          {"model":"tiny","max_tokens":8,"messages":[\(history)],
           "tools":[{"name":"read","input_schema":{},"defer_loading":true}]}
          """
        let data = try AnthropicMessages.chatBody(Data(request.utf8), countOnly: countOnly)
        let body = try JSONDecoder().decode(Fields.self, from: data)
        guard case .array(let tools) = body["tools"] else {
          throw AnthropicMessages.Invalid("Expected a tool catalog.")
        }
        expect(tools.count) == expected
      }
    }
  }

  func testSystemToolChangesAndSearchResultsMatchTokenCounting() throws {
    let input = """
      {"model":"tiny","max_tokens":8,
       "tools":[{"name":"read","defer_loading":true,"input_schema":{}},{"name":"list","input_schema":{}}],
       "messages":[
        {"role":"system","content":[
          {"type":"tool_removal","tool":{"type":"tool_reference","name":"list"}},
          {"type":"text","text":"Use tools."},
          {"type":"tool_addition","tool":{"type":"tool_definition",
            "definition":{"name":"read","description":"new","input_schema":{"type":"object"}}}}]},
        {"role":"assistant","content":[{"type":"tool_use","name":"search","input":{},"id":"a"}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"a",
          "content":[{"type":"tool_reference","tool_name":"read"}]}]}]}
      """
    for countOnly in [true, false] {
      let data = try AnthropicMessages.chatBody(Data(input.utf8), countOnly: countOnly)
      let body = try JSONDecoder().decode(Fields.self, from: data)
      guard case .array(let tools) = body["tools"], case .object(let tool) = tools.first,
        case .object(let function) = tool["function"], case .array(let messages) = body["messages"],
        case .object(let last) = messages.last
      else { throw AnthropicMessages.Invalid("Expected a tool and its result.") }
      expect(tools.count) == 1
      expect(function["name"]) == .string("read")
      expect(function["description"]) == .string("new")
      expect(messages.first)
        == .object(["role": .string("system"), "content": .string("Use tools.")])
      expect(last["content"]) == .string("\nAvailable tool: read\n")
    }
  }

  func testConvertsBufferedToolUseAndUsage() throws {
    let input = #"""
      {"id":"answer","choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[
        {"id":"c","function":{"name":"read","arguments":"{\"file_id\":1}"}}
      ]}}],"usage":{"prompt_tokens":5,"completion_tokens":7}}
      """#
    let response = AnthropicMessages.response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(input.utf8)),
      model: "tiny"
    )
    guard case .buffered(200, _, let data) = response else {
      throw AnthropicMessages.Invalid("Expected a message.")
    }
    let body = try JSONDecoder().decode(Fields.self, from: data)
    expect(body["stop_reason"]) == .string("tool_use")
    expect(body["usage"]) == .object(["input_tokens": .int(5), "output_tokens": .int(7)])
    expect(body["content"])
      == .array([
        .object([
          "type": .string("tool_use"), "id": .string("c"), "name": .string("read"),
          "input": .object(["file_id": .int(1)]),
        ])
      ])
  }

  func testTranslatesSplitUTF8AndToolArgumentsWithTrailingUsage() async throws {
    let input = #"""
      data: {"id":"m","choices":[{"delta":{"reasoning_content":"inspect","content":"猫"}}]}

      data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"read","arguments":"{"}}]}}]}

      data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}}]}

      data: {"choices":[{"finish_reason":"tool_calls"}]}

      data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":7}}

      data: [DONE]


      """#
    let frames = try await streamFrames(input)
    checkEvents(frames)
  }

  private func streamFrames(_ input: String) async throws -> [Fields] {
    let events = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      for byte in input.utf8 {
        sink.yield(.rawBytes(Data([byte])))
      }
      sink.finish()
    }
    let result = AnthropicMessages.response(
      .streaming(
        statusCode: 200,
        contentType: "text/event-stream",
        events: events,
        appendDoneFrame: true,
        lifetimeToken: nil
      ),
      model: "tiny"
    )
    guard case .streaming(_, _, let converted, false, _) = result else {
      throw AnthropicMessages.Invalid("Expected a Messages stream without an OpenAI terminator.")
    }
    var frames: [Fields] = []
    for try await event in converted {
      guard case .rawBytes(let data) = event, let frame = String(data: data, encoding: .utf8),
        let line = frame.components(separatedBy: "\n").first(where: { $0.hasPrefix("data: ") })
      else { throw AnthropicMessages.Invalid("Expected a server-sent event.") }
      frames.append(try JSONDecoder().decode(Fields.self, from: Data(line.dropFirst(6).utf8)))
    }
    return frames
  }

  private func checkEvents(_ frames: [Fields]) {
    let types = frames.compactMap { frame -> String? in
      guard case .string(let type) = frame["type"] else { return nil }
      return type
    }
    expect(types) == [
      "message_start", "content_block_start", "content_block_delta", "content_block_stop",
      "content_block_start", "content_block_delta", "content_block_stop",
      "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
      "message_delta", "message_stop",
    ]
    let deltas = frames.filter { $0["type"] == .string("content_block_delta") }
    expect(deltas.first?["delta"])
      == .object([
        "type": .string("thinking_delta"), "thinking": .string("inspect"),
      ])
    expect(deltas.dropFirst().first?["delta"])
      == .object([
        "type": .string("text_delta"), "text": .string("猫"),
      ])
    let starts = frames.filter { $0["type"] == .string("content_block_start") }
    expect(starts.compactMap { $0["index"] }) == [.int(0), .int(1), .int(2)]
    expect(frames.dropLast().last?["usage"])
      == .object([
        "input_tokens": .int(5), "output_tokens": .int(7),
      ])
  }

  func testConvertsBackendErrorWithoutChangingHTTPStatus() throws {
    let backend = backendErrorResult(statusCode: 429, message: "Busy", type: "rate_limit")
    let response = AnthropicMessages.response(backend, model: "tiny")
    guard case .buffered(429, _, let data) = response else {
      throw AnthropicMessages.Invalid("Expected a rate limit response.")
    }
    let body = try JSONDecoder().decode(Fields.self, from: data)
    expect(body["type"]) == .string("error")
    expect(body["error"])
      == .object([
        "type": .string("rate_limit_error"), "message": .string("Busy"),
      ])
  }
}

// MARK: - AnthropicMessagesTests

extension AnthropicMessagesTests {
  func testBufferedStopReportsTheExactMatchedSequence() throws {
    let input = #"""
      {"id":"a","choices":[{"message":{"content":"answer"},"finish_reason":"stop","stop_sequence":" 終\n"}],
       "usage":{"prompt_tokens":4,"completion_tokens":2}}
      """#
    let response = AnthropicMessages.response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(input.utf8)),
      model: "tiny")
    guard case .buffered(200, _, let data) = response else {
      throw AnthropicMessages.Invalid("Expected a buffered reply.")
    }
    let body = try JSONDecoder().decode(Fields.self, from: data)
    expect(body["stop_reason"]) == .string("stop_sequence")
    expect(body["stop_sequence"]) == .string(" 終\n")
    expect(body["content"])
      == .array([.object(["type": .string("text"), "text": .string("answer")])])
  }

  func testStreamingStopRetainsTheMatchThroughTrailingUsage() async throws {
    let cases: [(String, Fields)] = [
      (
        #"{"finish_reason":"stop","stop_sequence":" 終\n"}"#,
        ["stop_reason": .string("stop_sequence"), "stop_sequence": .string(" 終\n")]
      ),
      (
        #"{"finish_reason":"stop"}"#,
        ["stop_reason": .string("end_turn"), "stop_sequence": .null]
      ),
      (
        #"{"finish_reason":"length","stop_sequence":"ignored"}"#,
        ["stop_reason": .string("max_tokens"), "stop_sequence": .null]
      ),
    ]
    for (choice, expected) in cases {
      let input = """
        data: {"id":"m","choices":[{"delta":{"content":"answer"}}]}

        data: {"id":"m","choices":[\(choice)]}

        data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}

        data: [DONE]


        """
      let frames = try await streamFrames(input)
      let deltas = frames.filter { $0["type"] == .string("message_delta") }
      expect(deltas.count) == 1
      expect(deltas.first?["delta"]) == .object(expected)
      expect(deltas.first?["usage"])
        == .object(["input_tokens": .int(4), "output_tokens": .int(2)])
      expect(frames.last?["type"]) == .string("message_stop")
    }
  }

  private func reasoningBody(_ options: String, countOnly: Bool) throws -> Fields {
    let generation = countOnly ? "" : #","max_tokens":2048"#
    let request = """
      {"model":"tiny","messages":[{"role":"user","content":"Hi"}],\(options)\(generation)}
      """
    let payload = try AnthropicMessages.chatBody(Data(request.utf8), countOnly: countOnly)
    return try JSONDecoder().decode(Fields.self, from: payload)
  }

  func testEffortControlsTheTemplateWithoutCreatingABudget() throws {
    for level in ["none", "off", "on", "minimal", "low", "medium", "high", "xhigh", "max"] {
      let options = #""output_config":{"effort":"\#(level)"}"#
      for countOnly in [true, false] {
        let body = try reasoningBody(options, countOnly: countOnly)
        expect(body["reasoning_effort"]) == .string(level)
        expect(body["enable_thinking"]) == .bool(level != "none" && level != "off")
        expect(body["thinking_budget"]) == nil
        if countOnly {
          expect(body["max_tokens"]) == nil
        } else {
          expect(body["max_tokens"]) == .int(2_048)
        }
      }
    }
  }

  func testTemplateEffortAndExplicitTokenBudgetsApplyToCountsAndGeneration() throws {
    let enabled = """
      "thinking":{"type":"enabled","budget_tokens":1536},
      "chat_template_kwargs":{"reasoning_effort":"xhigh","enable_thinking":true},
      "thinking_token_budget":1536
      """
    let adaptive = """
      "thinking":{"type":"adaptive"},"output_config":{"effort":"minimal"},
      "thinking_token_budget":24,"thinking_budget":24
      """
    for countOnly in [true, false] {
      let explicit = try reasoningBody(enabled, countOnly: countOnly)
      expect(explicit["reasoning_effort"]) == .string("xhigh")
      expect(explicit["enable_thinking"]) == .bool(true)
      expect(explicit["thinking_budget"]) == .int(1_536)
      let bounded = try reasoningBody(adaptive, countOnly: countOnly)
      expect(bounded["reasoning_effort"]) == .string("minimal")
      expect(bounded["thinking_budget"]) == .int(24)
      let budgetOnly = try reasoningBody(#""thinking_token_budget":0"#, countOnly: countOnly)
      expect(budgetOnly["enable_thinking"]) == .bool(true)
      expect(budgetOnly["thinking_budget"]) == .int(0)
      expect(budgetOnly["reasoning_effort"]) == nil
    }
  }

  func testExplicitThinkingSwitchOverridesThinkingTypeWhenEffortAgrees() throws {
    let disabled = """
      "thinking":{"type":"adaptive"},"output_config":{"effort":"none"},
      "chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"off"}
      """
    let off = try reasoningBody(disabled, countOnly: true)
    expect(off["enable_thinking"]) == .bool(false)
    expect(off["reasoning_effort"]) == .string("none")
    let enabled = """
      "thinking":{"type":"disabled"},"enable_thinking":true,"output_config":{"effort":"high"}
      """
    let on = try reasoningBody(enabled, countOnly: false)
    expect(on["enable_thinking"]) == .bool(true)
    expect(on["reasoning_effort"]) == .string("high")
  }

  func testRejectsInvalidOrConflictingEffortSwitchesAndBudgets() {
    for options in [
      #""output_config":{"effort":"unknown"}"#,
      #""chat_template_kwargs":{"reasoning_effort":true}"#,
      #""chat_template_kwargs":{"reasoning_effort":"high","enable_thinking":false}"#,
      #""output_config":{"effort":"low"},"chat_template_kwargs":{"reasoning_effort":"high"}"#,
      #""enable_thinking":true,"output_config":{"effort":"none"}"#,
      #""thinking":{"type":"disabled"},"output_config":{"effort":"high"}"#,
      #""thinking":{"type":"adaptive"},"chat_template_kwargs":{"reasoning_effort":"off"}"#,
      #""thinking":{"type":"enabled","budget_tokens":1024},"thinking_token_budget":1025"#,
      #""thinking_token_budget":0,"output_config":{"effort":"off"}"#,
      #""enable_thinking":false,"chat_template_kwargs":{"enable_thinking":true}"#,
    ] {
      for countOnly in [false, true] {
        expect(try self.reasoningBody(options, countOnly: countOnly)).to(throwError())
      }
    }
  }
}
