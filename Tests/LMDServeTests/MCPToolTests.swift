//
//  MCPToolTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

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
}
