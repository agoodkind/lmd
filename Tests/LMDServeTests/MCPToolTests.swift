//
//  MCPToolTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Hummingbird
import Nimble
import Synchronization
import XCTest

@testable import LMDServeSupport
@testable import lmd_serve

final class MCPToolTests: XCTestCase {
  private typealias Fields = OpenAIResponses.Fields

  private func tool(name: String) throws -> MCPToolCatalog.Definition {
    try MCPToolCatalog.Definition(
      server: "local",
      name: name,
      description: "Read a test record.",
      schema: Data(#"{"type":"object","properties":{"record_id":{"type":"integer"}}}"#.utf8)
    )
  }

  func testClientToolsTakePriorityAndKeepArgumentNames() throws {
    let catalog = try MCPToolCatalog([tool(name: "read"), tool(name: "lookup")])
    let request = Data(
      """
      {"model":"tiny","tools":[{"type":"function","function":{"name":"local__read","description":"own"}}]}
      """.utf8)
    let augmented = try catalog.applying(to: request)
    let fields = try JSONDecoder().decode(Fields.self, from: augmented)
    guard case .array(let tools) = fields["tools"], case .object(let original) = tools.first,
      case .object(let additional) = tools.last,
      case .object(let function) = additional["function"],
      case .object(let schema) = function["parameters"],
      case .object(let properties) = schema["properties"]
    else { throw MCPToolCatalog.Failure.invalidRequest }
    expect(tools.count) == 2
    expect(original["function"])
      == .object(["name": .string("local__read"), "description": .string("own")])
    expect(function["name"]) == .string("local__lookup")
    expect(properties["record_id"]) == .object(["type": .string("integer")])
  }

  func testOptOutAndStructuredDecodingExcludeTools() throws {
    let catalog = try MCPToolCatalog([tool(name: "read")])
    for input in [
      #"{"model":"tiny","tool_choice":"none"}"#,
      #"{"model":"tiny","structured_outputs":{"choice":["yes","no"]}}"#,
      #"{"model":"tiny","guided_grammar":"root ::= \"yes\""}"#,
      #"{"model":"tiny","response_format":{"type":"json_object"}}"#,
    ] {
      let data = Data(input.utf8)
      expect(try catalog.applying(to: data)) == data
    }
    expect(try MCPToolCatalog([self.tool(name: "same"), self.tool(name: "same")])).to(throwError())
    expect(try self.tool(name: "a b")).to(throwError())
  }

  func testNamedToolsPreserveTheFunctionAndNamespace() async throws {
    let messages = """
      {"model":"tiny","messages":[{"role":"user","content":"test"}],
       "tool_choice":{"type":"tool","name":"local__read"}}
      """
    let chat = try AnthropicMessages.chatBody(Data(messages.utf8), countOnly: true)
    let responses = """
      {"model":"tiny","input":"test","tools":[{"type":"namespace","name":"local",
       "tools":[{"type":"function","name":"read"}]}],
       "tool_choice":{"type":"function","name":"read","namespace":"local"}}
      """
    let converted = try await OpenAIResponses().prepare(Data(responses.utf8))
    for body in [chat, converted.chatBody] {
      let fields = try JSONDecoder().decode(Fields.self, from: body)
      expect(fields["tool_choice"])
        == .object([
          "type": .string("function"), "function": .object(["name": .string("local__read")]),
        ])
    }
  }

  func testRequiredToolChoiceSurvivesBothAdapters() async throws {
    let messages = """
      {"model":"tiny","messages":[{"role":"user","content":"test"}],
       "tool_choice":{"type":"any","disable_parallel_tool_use":true}}
      """
    let chat = try AnthropicMessages.chatBody(Data(messages.utf8), countOnly: true)
    let input = """
      {"model":"tiny","input":"test","tool_choice":"required","parallel_tool_calls":false}
      """
    let converted = try await OpenAIResponses().prepare(Data(input.utf8))
    for body in [chat, converted.chatBody] {
      let fields = try JSONDecoder().decode(Fields.self, from: body)
      expect(fields["tool_choice"]) == .string("required")
      expect(fields["parallel_tool_calls"]) == .bool(false)
    }
  }

  func testAdaptersPreserveCacheScopeAndOptOut() async throws {
    let messages = """
      {"model":"tiny","messages":[{"role":"user","content":"test"}],
       "tool_choice":{"type":"none"},"cache_salt":"one"}
      """
    let chat = try AnthropicMessages.chatBody(Data(messages.utf8), countOnly: true)
    let responses = Data(
      #"{"model":"tiny","input":"test","tool_choice":"none","cache_salt":"one"}"#.utf8)
    let converted = try await OpenAIResponses().prepare(responses)
    for body in [chat, converted.chatBody] {
      let fields = try JSONDecoder().decode(Fields.self, from: body)
      expect(fields["cache_salt"]) == .string("one")
      expect(fields["tool_choice"]) == .string("none")
    }
  }

  func testResponsesContinueThroughTwoExternalMCPToolResults() async throws {
    try await withConversationPeer { gateway, token in
      try await verifyConversation(gateway: gateway, token: token)
    }
  }

  private func withConversationPeer(
    _ run: (MCPGateway, String) async throws -> Void
  ) async throws {
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appending(component: UUID().uuidString)
    try manager.createDirectory(
      at: root, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    addTeardownBlock { try manager.removeItem(at: root) }

    #if SWIFT_PACKAGE
      let bundle = Bundle.module
    #else
      let bundle = Bundle(for: MCPToolTests.self)
    #endif
    guard let fixture = bundle.url(forResource: "mcp_conversation_peer", withExtension: "rb") else {
      fail("The MCP conversation peer fixture is missing.")
      return
    }
    let token = UUID().uuidString
    let key = root.appending(component: "key")
    try Data(token.utf8).write(to: key)
    let configuration = PeerConfiguration(
      apiKeyFile: key.path,
      mcpServers: ["fixture": .init(command: "/usr/bin/ruby", args: [fixture.path])])
    try JSONEncoder().encode(configuration).write(
      to: root.appending(component: "mcp.json"))
    guard let gateway = try MCPGateway.load(directory: root.path) else {
      fail("The MCP gateway did not load the conversation peer.")
      return
    }
    do {
      try await run(gateway, token)
    } catch {
      await gateway.shutdown()
      throw error
    }
    await gateway.shutdown()
  }

  private struct PeerConfiguration: Encodable {
    struct Server: Encodable {
      let command: String
      let args: [String]
    }

    let apiKeyFile: String
    let exposeTools = true
    let mcpServers: [String: Server]
  }

  private func verifyConversation(gateway: MCPGateway, token: String) async throws {
    let responses = OpenAIResponses()
    let first = try await responses.prepare(
      Data(#"{"model":"tiny","input":"Look up record 42."}"#.utf8))
    let ingress = try parseChatIngress(endpoint: .chatCompletions, bodyData: first.chatBody)
    let augmented = try await gateway.applying(
      to: ingress, request: request(path: "/v1/chat/completions", token: token))
    let chat = try JSONDecoder().decode(Fields.self, from: augmented.bodyData)
    guard case .array(let tools) = chat["tools"] else {
      throw MCPToolCatalog.Failure.invalidRequest
    }
    let names = tools.compactMap { tool -> String? in
      guard case .object(let entry) = tool, case .object(let function) = entry["function"],
        case .string(let name) = function["name"]
      else { return nil }
      return name
    }
    expect(names.sorted()) == ["fixture__detail", "fixture__lookup"]

    let lookup = try await toolOutput(
      responses: responses,
      prepared: first,
      gateway: gateway,
      token: token,
      call: .init(id: "lookup_call", name: "fixture__lookup", arguments: #"{"number":42}"#))
    expect(lookup["output"]) == .string("record-42")
    let second = try await responses.prepare(continuation(after: first.id, output: lookup))

    guard let record = lookup["output"] else { throw MCPToolCatalog.Failure.invalidRequest }
    let detailData = try JSONEncoder().encode(["record": record])
    guard let detailArguments = String(data: detailData, encoding: .utf8) else {
      throw MCPToolCatalog.Failure.invalidRequest
    }
    let detail = try await toolOutput(
      responses: responses,
      prepared: second,
      gateway: gateway,
      token: token,
      call: .init(id: "detail_call", name: "fixture__detail", arguments: detailArguments))
    expect(detail["output"]) == .string("detail for record-42")
    let third = try await responses.prepare(continuation(after: second.id, output: detail))
    let history = try JSONDecoder().decode(Fields.self, from: third.chatBody)
    guard case .array(let messages) = history["messages"] else {
      throw MCPToolCatalog.Failure.invalidRequest
    }
    let results = messages.filter { message in
      guard case .object(let fields) = message else { return false }
      return fields["role"] == .string("tool")
    }
    let expected: [Fields] = [
      [
        "role": .string("tool"), "tool_call_id": .string("lookup_call"),
        "content": .string("record-42"),
      ],
      [
        "role": .string("tool"), "tool_call_id": .string("detail_call"),
        "content": .string("detail for record-42"),
      ],
    ]
    expect(results) == expected.map { .object($0) }
  }

  private func continuation(after id: String, output: Fields) throws -> Data {
    try JSONEncoder().encode(
      ["previous_response_id": .string(id), "input": .array([.object(output)])] as Fields)
  }

  private func request(path: String, token: String, body: Data = Data()) -> Request {
    Request(
      head: .init(
        method: .post,
        scheme: "http",
        authority: "localhost",
        path: path,
        headerFields: [.authorization: "Bearer " + token]),
      body: .init(buffer: ByteBuffer(data: body)))
  }

  private final class ToolResponseWriter: ResponseBodyWriter, Sendable {
    let data = Mutex(Data())
    let finished = Mutex(false)

    func write(_ buffer: ByteBuffer) {
      data.withLock { $0.append(contentsOf: buffer.readableBytesView) }
    }

    func finish(_: HTTPFields?) {
      finished.withLock { $0 = true }
    }
  }

  private struct ConversationCall {
    let id: String
    let name: String
    let arguments: String
  }

  private func toolOutput(
    responses: OpenAIResponses,
    prepared: OpenAIResponses.Prepared,
    gateway: MCPGateway,
    token: String,
    call: ConversationCall
  ) async throws -> Fields {
    let function: Fields = ["name": .string(call.name), "arguments": .string(call.arguments)]
    let toolCall: Fields = ["id": .string(call.id), "function": .object(function)]
    let message: Fields = ["tool_calls": .array([.object(toolCall)])]
    let choice: Fields = ["message": .object(message), "finish_reason": .string("tool_calls")]
    let chat: Fields = ["choices": .array([.object(choice)])]
    let reply = await responses.response(
      .buffered(
        statusCode: 200, contentType: "application/json", body: try JSONEncoder().encode(chat)),
      for: prepared)
    guard case .buffered(200, _, let body) = reply else {
      throw MCPToolCatalog.Failure.invalidRequest
    }
    let fields = try JSONDecoder().decode(Fields.self, from: body)
    guard case .array(let output) = fields["output"], case .object(let tool) = output.first,
      case .string(let toolName) = tool["name"], case .string(let callID) = tool["call_id"],
      case .string(let parameters) = tool["arguments"]
    else { throw MCPToolCatalog.Failure.invalidRequest }
    expect(callID) == call.id
    let decoded = try JSONDecoder().decode(Fields.self, from: Data(parameters.utf8))
    let execution: Fields = ["tool_name": .string(toolName), "arguments": .object(decoded)]
    let result = await gateway.respond(
      request(path: "/v1/mcp/execute", token: token, body: try JSONEncoder().encode(execution)))
    expect(result.status) == .ok
    let writer = ToolResponseWriter()
    try await result.body.write(writer)
    expect(writer.finished.withLock { $0 }) == true
    let executed = try JSONDecoder().decode(Fields.self, from: writer.data.withLock { $0 })
    expect(executed["tool_name"]) == .string(toolName)
    expect(executed["is_error"]) == .bool(false)
    guard case .object(let structured) = executed["structured_content"],
      let value = structured["value"]
    else { throw MCPToolCatalog.Failure.invalidRequest }
    return ["type": .string("function_call_output"), "call_id": .string(callID), "output": value]
  }
}
