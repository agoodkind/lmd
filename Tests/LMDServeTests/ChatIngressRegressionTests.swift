//
//  ChatIngressRegressionTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMRuntime
import XCTest

@testable import LMDServeSupport

final class ChatIngressRegressionTests: XCTestCase {
  private typealias Fields = OpenAIResponses.Fields

  func testProfilePreservesScoringInputsAndJudgmentModelObject() throws {
    let profileData = Data(
      #"{"modelID":"org/model","name":"brief","defaults":{"temperature":0,"max_tokens":10}}"#.utf8)
    let profile = try JSONDecoder().decode(ModelProfile.self, from: profileData)
    let data = Data(
      """
      {"model":"org/model:brief","id":"row","state":"x","question":"Which?",
       "options":[{"id":"one","description":"One"},{"id":"two","description":"Two"}]}
      """.utf8)
    let ingress = try parseChatIngress(endpoint: .judgments, bodyData: data)
    let effective = try ingress.applying(profile)
    expect(effective.modelID) == "org/model"
    expect(effective.bodyData) == data

    let backend = BackendChatResult.buffered(
      statusCode: 200,
      contentType: "application/json",
      body: Data(#"{"model":{"id":"/local/path"},"option_logits":[1,2]}"#.utf8)
    )
    let result = canonicalizeBackendChatResult(backend, requestedModelID: ingress.modelID)
    guard case .buffered(_, _, let body) = result else { throw OpenAIResponses.Failure.backend }
    let fields = try JSONDecoder().decode(Fields.self, from: body)
    expect(fields["model"]) == .object(["id": .string(profile.id)])
    expect(fields["option_logits"]) == .array([.int(1), .int(2)])
    let chat = try parseChatIngress(endpoint: .chatCompletions, bodyData: data)
    let generated = try chat.applying(profile)
    let request = try JSONDecoder().decode(Fields.self, from: generated.bodyData)
    expect(request["max_tokens"]) == .int(10)
    expect(request["model"]) == .string("org/model")
  }

  func testResponsesTranslatesStructuredOutputAndRejectsUnknownFormats() async throws {
    let storage = OpenAIResponses()
    let request = Data(
      """
      {"model":"tiny","input":"hello","text":{"format":{"type":"json_schema","name":"answer",
       "strict":true,"schema":{"type":"object","properties":{"ok":{"const":true}}}}}}
      """.utf8)
    let prepared = try await storage.prepare(request)
    let fields = try JSONDecoder().decode(Fields.self, from: prepared.chatBody)
    guard case .object(let format) = fields["response_format"],
      case .object(let specification) = format["json_schema"]
    else { throw OpenAIResponses.Failure.backend }
    expect(format["type"]) == .string("json_schema")
    expect(specification["name"]) == .string("answer")
    expect(specification["strict"]) == .bool(true)
    expect(specification["schema"])
      == .object([
        "type": .string("object"), "properties": .object(["ok": .object(["const": .bool(true)])]),
      ])
    let object = Data(
      #"{"model":"tiny","input":"hello","text":{"format":{"type":"json_object"}}}"#.utf8)
    let plain = try await storage.prepare(object)
    let body = try JSONDecoder().decode(Fields.self, from: plain.chatBody)
    expect(body["response_format"]) == .object(["type": .string("json_object")])
    let unsupported = Data(
      #"{"model":"tiny","input":"hello","text":{"format":{"type":"xml"}}}"#.utf8)
    do {
      _ = try await storage.prepare(unsupported)
      fail("Unsupported output formats must fail before inference.")
    } catch {
      guard case .buffered(400, _, _) = OpenAIResponses.error(error) else { throw error }
    }
  }

  func testResponsesPreservesToolArgumentsAcrossSplitUTF8Events() async throws {
    let storage = OpenAIResponses()
    let request = try await storage.prepare(
      Data(#"{"model":"tiny","input":"hello","stream":true}"#.utf8))
    let prefix =
      #"data: {"id":"m","choices":[{"delta":{"tool_calls":["#
      + #"{"index":0,"id":"c","function":{"name":"read","arguments":"{\"text\":\""#
    let size = 4_096
    let padding = String(repeating: "a", count: size * 2 - prefix.utf8.count - 1)
    let suffix = #"\"}"}}]},"finish_reason":"tool_calls"}]}"#
    let bytes = Data((prefix + padding + "猫" + suffix + "\r\n\r\ndata: [DONE]\n\n").utf8)
    let source = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      for start in stride(from: 0, to: bytes.count, by: size) {
        sink.yield(.rawBytes(bytes[start..<min(start + size, bytes.count)]))
      }
      sink.finish()
    }
    let backend = BackendChatResult.streaming(
      statusCode: 200,
      contentType: "text/event-stream",
      events: source,
      appendDoneFrame: false,
      lifetimeToken: nil
    )
    let chat = canonicalizeBackendChatResult(backend, requestedModelID: request.model)
    let response = await storage.response(chat, for: request)
    guard case .streaming(_, _, let events, _, _) = response else {
      throw OpenAIResponses.Failure.backend
    }
    var completed = false
    for try await event in events {
      if case .rawBytes(let data) = event, data.starts(with: "event: response.completed".utf8) {
        completed = true
      }
    }
    expect(completed) == true
    guard case .buffered(200, _, let data) = await storage.retrieve(request.id) else {
      throw OpenAIResponses.Failure.backend
    }
    let fields = try JSONDecoder().decode(Fields.self, from: data)
    guard case .array(let items) = fields["output"], case .object(let call) = items.first else {
      throw OpenAIResponses.Failure.backend
    }
    expect(call["arguments"]) == .string("{\"text\":\"\(padding)猫\"}")
  }
}
