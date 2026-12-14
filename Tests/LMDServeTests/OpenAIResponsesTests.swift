//
//  OpenAIResponsesTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class OpenAIResponsesTests: XCTestCase {
  private typealias Fields = OpenAIResponses.Fields

  private let namespaces = """
    [
      {"type":"namespace","name":"a","description":"A","tools":[
        {"type":"function","name":"read","description":"Read","parameters":{"type":"object"},"strict":true}
      ]},
      {"type":"function","name":"a__read"},
      {"type":"namespace","name":"b","tools":[{"type":"function","name":"read"}]}
    ]
    """

  func testRouteFailureDistinguishesMalformedInputFromHostFailure() async throws {
    let storage = OpenAIResponses()
    let invalid = try await storage.serve(Data("{}".utf8)) { _ in
      XCTFail("An invalid request should never start inference.")
      throw URLError(.cannotConnectToHost)
    }
    let valid = Data(#"{"model":"tiny","input":"Hi"}"#.utf8)
    let failed = try await storage.serve(valid) { _ in throw URLError(.cannotConnectToHost) }
    guard case .buffered(400, _, _) = invalid, case .buffered(502, _, _) = failed else {
      XCTFail("Expected HTTP 400 for invalid input and HTTP 502 for a host failure.")
      return
    }
  }

  func testInlinePDFNormalizesRawDataAndPreservesContentOrder() async throws {
    let storage = OpenAIResponses()
    let input = """
      {"model":"tiny","input":[{"role":"user","content":[
        {"type":"input_file","filename":"a.pdf","file_data":"JVBERi0="},
        {"type":"input_text","text":"Compare"},
        {"type":"input_file","file_data":"data:application/pdf;base64,JVBERi0x"}
      ]}]}
      """
    let request = try await storage.prepare(Data(input.utf8))
    let body = try JSONDecoder().decode(Fields.self, from: request.chatBody)
    guard case .array(let messages) = body["messages"], case .object(let user) = messages.first
    else { throw OpenAIResponses.Failure.backend }
    expect(user["content"])
      == .array([
        .object([
          "type": .string("file"),
          "file": .object(["file_data": .string("data:application/pdf;base64,JVBERi0=")]),
        ]),
        .object(["type": .string("text"), "text": .string("Compare")]),
        .object([
          "type": .string("file"),
          "file": .object(["file_data": .string("data:application/pdf;base64,JVBERi0x")]),
        ]),
      ])
  }

  func testInputFileRequiresInlineUserPDFWithoutCitationsOrPasswords() async throws {
    let storage = OpenAIResponses()
    let data = #""file_data":"JVBERi0=""#
    for (role, fields) in [
      ("assistant", data), ("developer", data), ("system", data),
      ("user", #"\#(data),"file_id":"f""#),
      ("user", #""file_url":"https://example.org/a.pdf""#),
      ("user", #""file_data":"https://example.org/a.pdf""#),
      ("user", #""file_data":"data:text/plain;base64,QQ==""#),
      ("user", #"\#(data),"citations":true"#), ("user", #"\#(data),"password":"test""#),
    ] {
      let input = """
        {"model":"tiny","input":[{"role":"\(role)","content":[{"type":"input_file",\(fields)}]}]}
        """
      do {
        _ = try await storage.prepare(Data(input.utf8))
        fail("An unsupported file request succeeded.")
      } catch {
        guard case OpenAIResponses.Failure.invalid(let message) = error else { throw error }
        expect(message).toNot(beEmpty())
      }
    }
  }

  private func toolNames(_ request: OpenAIResponses.Prepared) throws -> [String] {
    let body = try JSONDecoder().decode(Fields.self, from: request.chatBody)
    guard case .array(let tools) = body["tools"] else { throw OpenAIResponses.Failure.backend }
    return try tools.map { tool in
      guard case .object(let fields) = tool, case .object(let definition) = fields["function"],
        case .string(let name) = definition["name"]
      else { throw OpenAIResponses.Failure.backend }
      return name
    }
  }

  func testNamespacedCallsAvoidCollisionsAndSurviveChangesToFollowUpTools() async throws {
    let storage = OpenAIResponses()
    let input = #"{"model":"tiny","input":"read","tools":\#(namespaces)}"#
    let first = try await storage.prepare(Data(input.utf8))
    let names = try toolNames(first)
    expect(Set(names).count) == 3
    expect(names[1]) == "a__read"
    let response = """
      {"choices":[{"message":{"tool_calls":[{"id":"c","function":{"name":"\(names[0])","arguments":"{}"}}]},
       "finish_reason":"tool_calls"}]}
      """
    let backend = BackendChatResult.buffered(
      statusCode: 200, contentType: "application/json", body: Data(response.utf8))
    let body = try fields(await storage.response(backend, for: first))
    guard case .array(let items) = body["output"], case .object(let call) = items.first else {
      throw OpenAIResponses.Failure.backend
    }
    expect(call["name"]) == .string("read")
    expect(call["namespace"]) == .string("a")
    expect(call["call_id"]) == .string("c")
    let next = """
      {"previous_response_id":"\(first.id)",
       "tools":[{"type":"namespace","name":"a","tools":[{"type":"function","name":"read"}]}],
       "input":[{"type":"function_call_output","call_id":"c","output":"ok"}]}
      """
    let prepared = try await storage.prepare(Data(next.utf8))
    let followUpNames = try toolNames(prepared)
    let history = try JSONDecoder().decode(Fields.self, from: prepared.chatBody)
    guard case .array(let messages) = history["messages"],
      case .object(let assistant) = messages.dropLast().last,
      case .array(let calls) = assistant["tool_calls"], case .object(let saved) = calls.first,
      case .object(let function) = saved["function"]
    else { throw OpenAIResponses.Failure.backend }
    expect(function["name"]) == .string(followUpNames[0])
    expect(saved["namespace"]) == nil
    expect(saved["id"]) == .string("c")
  }

  func testStreamRestoresNamespaceInAllFunctionEventsAndReplayedInput() async throws {
    let storage = OpenAIResponses()
    let input = """
      {"model":"tiny","store":false,"stream":true,"input":"Q","tool_choice":"auto",
       "reasoning":{},"include":["reasoning.encrypted_content"],"tools":\(namespaces)}
      """
    let request = try await storage.prepare(Data(input.utf8))
    let chat = try JSONDecoder().decode(Fields.self, from: request.chatBody)
    expect(chat["enable_thinking"]) == nil
    let alias = try XCTUnwrap(toolNames(request).last)
    let payload = """
      data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"\(alias)","arguments":"{}"}}]}}]}

      data: {"choices":[{"finish_reason":"tool_calls"}]}


      """
    let source = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      sink.yield(.rawBytes(Data(payload.utf8)))
      sink.finish()
    }
    let frames = try await streamFrames(source, storage: storage, request: request)
    let calls = frames.compactMap { frame -> Fields? in
      guard case .object(let item) = frame["item"] else { return nil }
      return item
    }
    expect(calls.count) == 2
    for call in calls {
      expect(call["name"]) == .string("read")
      expect(call["namespace"]) == .string("b")
    }
    let done = frames.first { $0["type"] == .string("response.function_call_arguments.done") }
    expect(done?["namespace"]) == .string("b")
    expect(done?["name"]) == .string("read")
    let replay = """
      {"model":"tiny","tools":\(namespaces),"input":[
        {"type":"function_call","namespace":"b","name":"read","call_id":"c","arguments":"{}"}]}
      """
    let replayed = try await storage.prepare(Data(replay.utf8))
    let history = try JSONDecoder().decode(Fields.self, from: replayed.chatBody)
    guard case .array(let messages) = history["messages"], case .object(let first) = messages.first,
      case .array(let tools) = first["tool_calls"], case .object(let tool) = tools.first,
      case .object(let function) = tool["function"]
    else { throw OpenAIResponses.Failure.backend }
    expect(function["name"]) == .string(alias)
  }

  func testExplicitEffortControlsThinkingWithoutInventingABudget() async throws {
    let storage = OpenAIResponses()
    for effort in ["minimal", "low", "medium", "high", "xhigh", "max"] {
      let input = """
        {"model":"tiny","input":"Q","reasoning":{"effort":"\(effort)"},
         "include":["reasoning.encrypted_content"]}
        """
      let request = try await storage.prepare(Data(input.utf8))
      let body = try JSONDecoder().decode(Fields.self, from: request.chatBody)
      expect(body["enable_thinking"]) == .bool(true)
      expect(body["reasoning_effort"]) == .string(effort)
      expect(body["thinking_budget"]) == nil
    }
  }

}

// MARK: - OpenAIResponsesTests

extension OpenAIResponsesTests {
  func testReasoningSwitchesAndBudgetValidation() async throws {
    let storage = OpenAIResponses()
    let input = """
      {"model":"tiny","input":"Q","reasoning":{"effort":"on"},"thinking_token_budget":48,
       "cache_salt":"tenant","tool_choice":"none"}
      """
    let request = try await storage.prepare(Data(input.utf8))
    let body = try JSONDecoder().decode(Fields.self, from: request.chatBody)
    expect(body["enable_thinking"]) == .bool(true)
    expect(body["thinking_budget"]) == .int(48)
    expect(body["cache_salt"]) == .string("tenant")
    expect(body["tool_choice"]) == .string("none")
    for effort in ["none", "off"] {
      let disabled = #"{"model":"tiny","input":"Q","reasoning":{"effort":"\#(effort)"}}"#
      let result = try await storage.prepare(Data(disabled.utf8))
      let chat = try JSONDecoder().decode(Fields.self, from: result.chatBody)
      expect(chat["enable_thinking"]) == .bool(false)
    }
    for setting in [
      #""reasoning":{"effort":"unknown"}"#, #""thinking_budget":-1"#,
      #""reasoning":{"effort":"high"},"enable_thinking":false"#,
      #""reasoning":{"effort":"none"},"enable_thinking":true"#,
      #""reasoning":{"effort":"low"},"chat_template_kwargs":{"reasoning_effort":"high"}"#,
      #""include":"reasoning.encrypted_content""#,
      #""reasoning":{"effort":"none"},"thinking_token_budget":30"#,
    ] {
      let invalid = #"{"model":"tiny","input":"Q",\#(setting)}"#
      do {
        _ = try await storage.prepare(Data(invalid.utf8))
        fail("An unsupported reasoning request succeeded.")
      } catch OpenAIResponses.Failure.invalid(let message) {
        guard !message.isEmpty else { throw OpenAIResponses.Failure.backend }
      }
    }
  }

  func testBufferedReasoningIsSeparateFromTheAnswer() async throws {
    let storage = OpenAIResponses()
    let data = Data(#"{"model":"tiny","input":"Q","enable_thinking":true}"#.utf8)
    let request = try await storage.prepare(data)
    let completion = """
      {"choices":[{"message":{"reasoning_content":"inspect","content":"A"},"finish_reason":"stop"}]}
      """
    let result = await storage.response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(completion.utf8)),
      for: request)
    guard case .array(let items) = try fields(result)["output"],
      case .object(let first) = items.first, case .object(let last) = items.last
    else { throw OpenAIResponses.Failure.backend }
    expect(first["type"]) == .string("reasoning")
    expect(first["summary"])
      == .array([
        .object(["type": .string("summary_text"), "text": .string("inspect")])
      ])
    expect(last["type"]) == .string("message")
  }

  private func fields(_ response: BackendChatResult, status: Int = 200) throws -> Fields {
    guard case let .buffered(code, _, body) = response, code == status else {
      throw OpenAIResponses.Failure.backend
    }
    return try JSONDecoder().decode(Fields.self, from: body)
  }

  private var reply: BackendChatResult {
    let response = """
      {"choices":[{"message":{"content":"A"},"finish_reason":"stop"}],
       "usage":{"prompt_tokens":4,"completion_tokens":1}}
      """
    return .buffered(statusCode: 200, contentType: "application/json", body: Data(response.utf8))
  }

  func testLeadingDeveloperMessagesShareOneSystemTurnWithoutChangingUserMessages() async throws {
    let input = """
      {"model":"tiny","input":[
        {"role":"developer","content":[{"type":"input_text","text":"Alpha"}]},
        {"role":"developer","content":[{"type":"input_text","text":"Beta"},
                                       {"type":"input_text","text":"Gamma"}]},
        {"role":"user","content":"One"},{"role":"user","content":"Two"}]}
      """
    let request = try await OpenAIResponses().prepare(Data(input.utf8))
    let chat = try JSONDecoder().decode(Fields.self, from: request.chatBody)
    let parts: [Fields.Value] = ["Alpha", "Beta", "Gamma"].map { text in
      .object(["type": .string("text"), "text": .string(text)])
    }
    expect(chat["messages"])
      == .array([
        .object(["role": .string("system"), "content": .array(parts)]),
        .object(["role": .string("user"), "content": .string("One")]),
        .object(["role": .string("user"), "content": .string("Two")]),
      ])
  }

  func testFollowUpInheritsModelAndMessagesButReplacesInstructions() async throws {
    let storage = OpenAIResponses(capacity: 1)
    let input = #"{"model":"tiny","instructions":"Old","input":"Q"}"#
    let first = try await storage.prepare(Data(input.utf8))
    let output = try fields(await storage.response(reply, for: first))
    let retrieved = try fields(await storage.retrieve(first.id))
    expect(retrieved) == output
    let next = """
      {"previous_response_id":"\(first.id)","input":"More","instructions":"New"}
      """
    let second = try await storage.prepare(Data(next.utf8))
    let chat = try JSONDecoder().decode(Fields.self, from: second.chatBody)
    expect(second.model) == "tiny"
    expect(chat["messages"])
      == .array([
        .object(["role": .string("system"), "content": .string("New")]),
        .object(["role": .string("user"), "content": .string("Q")]),
        .object(["role": .string("assistant"), "content": .string("A")]),
        .object(["role": .string("user"), "content": .string("More")]),
      ])
    _ = await storage.response(reply, for: second)
    _ = try fields(await storage.retrieve(first.id), status: 404)
    let retained = await storage.storeStatus()
    expect(retained.entries) == 1
    expect(retained.hits) == 2
    expect(retained.misses) == 1
    expect(retained.evictions) == 1
    let deletion = try fields(await storage.delete(second.id))
    expect(deletion["deleted"]) == .bool(true)
    _ = try fields(await storage.delete(second.id), status: 404)
    _ = try fields(await storage.retrieve(second.id), status: 404)
    do {
      _ = try await storage.prepare(Data(next.utf8))
      fail("The earlier response should have expired.")
    } catch {
      guard case OpenAIResponses.Failure.notFound = error else { throw error }
    }
    let empty = await storage.storeStatus()
    expect(empty.entries) == 0
    expect(empty.bytes) == 0
    expect(empty.evictions) == 1
    expect(empty.hits) == 2
    expect(empty.misses) == 3
  }

  func testStoreRecountsReplacementsAndOnlyEvictsUnderBytePressure() async throws {
    let limit = 128
    let storage = OpenAIResponses(capacity: 2, byteLimit: limit)
    let input = Data(#"{"model":"tiny","input":"Q"}"#.utf8)
    let first = try await storage.prepare(input)
    let second = try await storage.prepare(input)
    let answer = String(repeating: "A", count: 32)
    let body: Fields = ["answer": .string(answer)]
    _ = try await storage.save([:], request: first, assistant: .string("A"))
    let bytes = try await storage.save(body, request: first, assistant: .string(answer))
    let history = try JSONEncoder().encode(first.history + [.string(answer)])
    let replaced = await storage.storeStatus()
    expect(replaced.entries) == 1
    expect(replaced.bytes) == bytes.count + history.count
    expect(replaced.evictions) == 0
    _ = try fields(await storage.response(reply, for: first), status: 413)
    let original = try fields(await storage.retrieve(first.id))
    expect(original) == body
    let rejected = await storage.storeStatus()
    expect(rejected.bytes) == replaced.bytes
    expect(rejected.evictions) == 0
    _ = try await storage.save(body, request: second, assistant: .string(answer))
    let pressured = await storage.storeStatus()
    expect(pressured.entries) == 1
    expect(pressured.bytes) == replaced.bytes
    expect(pressured.evictions) == 1
    _ = try fields(await storage.retrieve(first.id), status: 404)
    _ = try fields(await storage.retrieve(second.id))
  }

  func testFunctionCallsAndOutputUseTheOriginalCallID() async throws {
    let storage = OpenAIResponses()
    let input = """
      {"model":"tiny","input":"Read","tools":[{"type":"function","name":"read","parameters":{"type":"object"}}]}
      """
    let first = try await storage.prepare(Data(input.utf8))
    let chat = try JSONDecoder().decode(Fields.self, from: first.chatBody)
    guard case .array(let tools) = chat["tools"], case .object(let tool) = tools.first,
      case .object(let function) = tool["function"]
    else { throw OpenAIResponses.Failure.backend }
    expect(function["name"]) == .string("read")
    let response = """
      {"choices":[{"message":{"tool_calls":[{"id":"call_1","function":{"name":"read","arguments":"{}"}}]},
       "finish_reason":"tool_calls"}]}
      """
    let backend = BackendChatResult.buffered(
      statusCode: 200, contentType: "application/json", body: Data(response.utf8))
    let body = try fields(await storage.response(backend, for: first))
    guard case .array(let items) = body["output"], case .object(let call) = items.first else {
      throw OpenAIResponses.Failure.backend
    }
    expect(call["call_id"]) == .string("call_1")
    let next = """
      {"previous_response_id":"\(first.id)","store":false,
       "input":[{"type":"function_call_output","call_id":"call_1","output":"ok"}]}
      """
    let second = try await storage.prepare(Data(next.utf8))
    let continuation = try JSONDecoder().decode(Fields.self, from: second.chatBody)
    guard case .array(let messages) = continuation["messages"] else {
      throw OpenAIResponses.Failure.backend
    }
    expect(messages.last)
      == .object([
        "role": .string("tool"), "tool_call_id": .string("call_1"), "content": .string("ok"),
      ])
    _ = await storage.response(reply, for: second)
    _ = try fields(await storage.retrieve(second.id), status: 404)
    let status = await storage.storeStatus()
    expect(status.entries) == 1
    expect(status.evictions) == 0
    expect(status.hits) == 1
    expect(status.misses) == 1
  }

  func testStreamingSavesTheSameResponseAsTheFinalEvent() async throws {
    let storage = OpenAIResponses()
    let input = #"{"model":"tiny","input":"Q","stream":true}"#
    let request = try await storage.prepare(Data(input.utf8))
    let source = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      let reason = #"data: {"choices":[{"delta":{"reasoning_content":"inspect"}}]}"#
      sink.yield(.rawBytes(Data((reason + "\n\n").utf8)))
      sink.yield(.content(id: "m", created: 1, model: "tiny", content: "Hello"))
      sink.yield(.finish(id: "m", created: 1, model: "tiny", finishReason: "length", usage: nil))
      sink.finish()
    }
    let frames = try await streamFrames(source, storage: storage, request: request)
    expect(frames.first?["type"]) == .string("response.created")
    let reasoning = frames.first { $0["type"] == .string("response.reasoning_summary_text.delta") }
    expect(reasoning?["delta"]) == .string("inspect")
    expect(reasoning?["summary_index"]) == .int(0)
    let text = frames.first { $0["type"] == .string("response.output_text.delta") }
    expect(text?["output_index"]) == .int(1)
    let finished = frames.filter { $0["type"] == .string("response.output_item.done") }
    expect(finished.compactMap { $0["output_index"] }) == [.int(0), .int(1)]
    expect(frames.last?["type"]) == .string("response.incomplete")
    let saved = try fields(await storage.retrieve(request.id))
    let status = await storage.storeStatus()
    expect(status.entries) == 1
    expect(status.bytes) > 0
    expect(status.hits) == 1
    expect(frames.last?["response"]) == .object(saved)
    expect(saved["incomplete_details"]) == .object(["reason": .string("max_output_tokens")])
  }

  private func streamFrames(
    _ source: AsyncThrowingStream<BackendStreamEvent, Error>,
    storage: OpenAIResponses,
    request: OpenAIResponses.Prepared
  ) async throws -> [Fields] {
    let backend = BackendChatResult.streaming(
      statusCode: 200,
      contentType: "text/event-stream",
      events: source,
      appendDoneFrame: true,
      lifetimeToken: nil
    )
    let response = await storage.response(backend, for: request)
    guard case .streaming(_, _, let events, false, _) = response else {
      throw OpenAIResponses.Failure.backend
    }
    var frames: [Fields] = []
    for try await event in events {
      guard case .rawBytes(let data) = event, let frame = String(data: data, encoding: .utf8),
        let payload = frame.components(separatedBy: "data: ").last
      else { throw OpenAIResponses.Failure.backend }
      let value = try JSONDecoder().decode(Fields.self, from: Data(payload.utf8))
      expect(value["sequence_number"]) == .int(frames.count)
      frames.append(value)
    }
    return frames
  }
}
