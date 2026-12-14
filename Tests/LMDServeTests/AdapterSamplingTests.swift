//
//  AdapterSamplingTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import XCTest

@testable import LMDServeSupport

final class AdapterSamplingTests: XCTestCase {
  private typealias Fields = [String: JSONValue]

  private enum Route: CaseIterable {
    case messages
    case responses
  }

  private func translate(_ route: Route, _ options: Fields, countOnly: Bool = false) async throws
    -> Fields
  {
    var input = options
    input["model"] = .string("tiny")
    let body: Data
    switch route {
    case .messages:
      input["messages"] = .array([.object(["role": .string("user"), "content": .string("Hi")])])
      if !countOnly { input["max_tokens"] = .int(128) }
      body = try AnthropicMessages.chatBody(JSONEncoder().encode(input), countOnly: countOnly)
    case .responses:
      input["input"] = .string("Hi")
      body = try await OpenAIResponses().prepare(JSONEncoder().encode(input)).chatBody
    }
    return try JSONDecoder().decode(Fields.self, from: body)
  }

  private func reject(_ route: Route, _ options: Fields, field: String) async throws {
    do {
      _ = try await translate(route, options)
      fail("\(route) accepted invalid \(field).")
    } catch {
      let message: String
      if let failure = error as? AnthropicMessages.Invalid {
        message = failure.localizedDescription
      } else if case OpenAIResponses.Failure.invalid(let reason) = error {
        message = reason
      } else {
        throw error
      }
      expect(message).to(contain(field))
    }
  }

  func testBothAdaptersForwardSamplingAndProgressAlongsideReasoning() async throws {
    let options: Fields = [
      "stream": .bool(true), "return_progress": .bool(true), "ignore_eos": .bool(true),
      "kv_bits": .int(4),
      "temperature": .double(0.75), "top_p": .double(0.9), "min_p": .double(0.2),
      "top_k": .int(-1), "seed": .int(-42), "repetition_penalty": .double(1.5),
      "presence_penalty": .double(-0.5), "frequency_penalty": .double(0.25),
    ]
    for route in Route.allCases {
      var input = options
      input["thinking_token_budget"] = .int(24)
      input[route == .messages ? "stop_sequences" : "stop"] = .array([.string("halt")])
      let body = try await translate(route, input)
      for (key, value) in options { expect(body[key]) == value }
      expect(body["stream_options"]) == .object(["include_usage": .bool(true)])
      expect(body["stop"]) == .array([.string("halt")])
      expect(body["thinking_budget"]) == .int(24)
    }
  }

  func testOmittedControlsStayAbsentAndSmallPositiveTemperaturesHaveAFloor() async throws {
    for route in Route.allCases {
      let plain = try await translate(route, ["logit_bias": .null])
      for key in ["top_p", "top_k", "temperature", "stop", "seed", "return_progress", "ignore_eos"]
      {
        expect(plain[key]) == nil
      }
      let options: Fields = [
        "logit_bias": .object([:]), "temperature": .double(0.001), "top_k": .int(0),
        "ignore_eos": .bool(false), "return_progress": .bool(false),
      ]
      let body = try await translate(route, options)
      expect(body["temperature"]) == .double(0.01)
      expect(body["top_k"]) == .int(0)
      expect(body["ignore_eos"]) == .bool(false)
      expect(body["return_progress"]) == .bool(false)
      let greedy = try await translate(
        route, ["temperature": .int(0), "normalize_greedy": .bool(true)])
      expect(greedy["normalize_greedy"]) == .bool(true)
    }
    let response = try await translate(.responses, ["stop": .string(" "), "temperature": .int(0)])
    expect(response["stop"]) == .string(" ")
    expect(response["temperature"]) == .int(0)
  }

  func testReportsInvalidControlsByNameOnBothRoutes() async throws {
    let invalid: [(String, JSONValue)] = [
      ("return_progress", .bool(true)), ("return_progress", .string("true")),
      ("stream", .int(1)), ("ignore_eos", .int(1)), ("ignore_eos", .null),
      ("normalize_greedy", .int(1)), ("kv_bits", .int(3)), ("kv_bits", .string("8")),
      ("temperature", .double(-0.5)), ("temperature", .int(3)), ("top_p", .int(0)),
      ("top_p", .double(1.1)), ("top_k", .double(1.5)), ("top_k", .int(-2)),
      ("min_p", .double(1.1)), ("min_p", .bool(false)), ("presence_penalty", .int(-3)),
      ("frequency_penalty", .int(3)), ("repetition_penalty", .int(0)), ("seed", .string("42")),
      ("logit_bias", .object(["10": .int(1)])), ("logit_bias", .array([])),
    ]
    for route in Route.allCases {
      for (key, value) in invalid {
        try await reject(route, [key: value], field: key)
      }
    }
  }

  func testIgnoreEOSRejectsGuidedOutputAndConstrainedChoices() async throws {
    let json: JSONValue = .object(["type": .string("json_object")])
    let schema: JSONValue = .object(["type": .string("json_schema"), "schema": .object([:])])
    let responses: [Fields] = [
      ["tool_choice": .string("required")], ["tool_choice": .string("none")],
      ["tool_choice": .object(["type": .string("function"), "name": .string("read")])],
      ["text": .object(["format": json])], ["guided_grammar": .string("grammar")],
      ["structured_outputs": .object(["json": .object([:])])],
    ]
    let messages: [Fields] = [
      ["tool_choice": .object(["type": .string("none")])],
      ["tool_choice": .object(["type": .string("any")])],
      ["tool_choice": .object(["type": .string("tool"), "name": .string("read")])],
      ["output_config": .object(["format": schema])],
    ]
    for (route, requests) in [(Route.messages, messages), (.responses, responses)] {
      for var input in requests {
        input["ignore_eos"] = .bool(true)
        try await reject(route, input, field: "ignore_eos")
      }
    }
    let automatic: Fields = [
      "ignore_eos": .bool(true), "tool_choice": .string("auto"),
      "parallel_tool_calls": .bool(false),
      "tools": .array([
        .object(["type": .string("function"), "name": .string("read"), "strict": .bool(true)])
      ]),
    ]
    let body = try await translate(.responses, automatic)
    expect(body["ignore_eos"]) == .bool(true)
  }

  func testStopsUseTheCorrectShapeAndBoundedLength() async throws {
    try await reject(.messages, ["stop_sequences": .string("end")], field: "stop_sequences")
    try await reject(
      .messages, ["stop_sequences": .array([.string("  ")])], field: "stop_sequences")
    let tooLong = String(repeating: "a", count: 16_385)
    for route in Route.allCases {
      let key = route == .messages ? "stop_sequences" : "stop"
      for value: JSONValue in [
        .array([.int(1)]), .array([.string(tooLong)]),
        .array(Array(repeating: .string("x"), count: 5)),
      ] {
        try await reject(route, [key: value], field: key)
      }
    }
  }

  func testMessageTokenCountingOmitsGenerationControls() async throws {
    let fields: Fields = [
      "top_k": .int(3), "ignore_eos": .bool(true), "stop_sequences": .array([.string("ok")]),
    ]
    let body = try await translate(.messages, fields, countOnly: true)
    for key in ["stream", "top_k", "ignore_eos", "stop"] { expect(body[key]) == nil }
    do {
      _ = try await translate(
        .messages, ["stream": .bool(true), "return_progress": .bool(true)], countOnly: true)
      fail("Token counts cannot report generation progress.")
    } catch {
      guard let failure = error as? AnthropicMessages.Invalid else { throw error }
      expect(failure.localizedDescription).to(contain("return_progress"))
    }
  }
}
