//
//  ResponseReasoningTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class ResponseReasoningTests: XCTestCase {
  private typealias Fields = OpenAIResponses.Fields

  private let phrase = "private fixture analysis"

  private func request(
    _ storage: OpenAIResponses, store: Bool, stream: Bool = false
  ) async throws -> OpenAIResponses.Prepared {
    let include = store ? #","include":["reasoning.encrypted_content"]"# : ""
    let json = """
      {"model":"tiny","input":"Q","stream":\(stream),"store":\(store),
       "reasoning":{"effort":"high","summary":"auto"}\(include)}
      """
    return try await storage.prepare(Data(json.utf8))
  }

  private func buffered(
    _ storage: OpenAIResponses, request: OpenAIResponses.Prepared, status: Int = 200
  ) async throws -> Fields {
    let json = """
      {"choices":[{"message":{"reasoning_content":"\(phrase)","content":"answer"},"finish_reason":"stop"}]}
      """
    let result = await storage.response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(json.utf8)),
      for: request)
    guard case .buffered(status, _, let data) = result else {
      throw OpenAIResponses.Failure.backend
    }
    let raw = try XCTUnwrap(String(data: data, encoding: .utf8))
    expect(raw).toNot(contain(phrase))
    return try JSONDecoder().decode(Fields.self, from: data)
  }

  private func replay(
    _ storage: OpenAIResponses, item: Fields, model: String = "tiny"
  ) async throws -> Fields {
    let fields: Fields = [
      "model": .string(model), "store": .bool(false),
      "input": .array([
        .object(item),
        .object([
          "type": .string("message"), "role": .string("assistant"), "content": .string("answer"),
        ]),
        .object(["role": .string("user"), "content": .string("more")]),
      ]),
    ]
    let prepared = try await storage.prepare(JSONEncoder().encode(fields))
    return try JSONDecoder().decode(Fields.self, from: prepared.chatBody)
  }

  private func item(_ response: Fields) throws -> Fields {
    guard case .array(let output) = response["output"], case .object(let item) = output.first,
      case .string(let encrypted) = item["encrypted_content"], !encrypted.isEmpty
    else { throw OpenAIResponses.Failure.backend }
    expect(item["summary"]) == .array([])
    expect(item["content"]) == nil
    return item
  }

  func testStatelessReplaySurvivesANewResponseStoreWithTheSameKey() async throws {
    let key = SymmetricKey(size: .bits256)
    let storage = OpenAIResponses { key }
    let prepared = try await request(storage, store: false)
    let response = try await buffered(storage, request: prepared)
    let encrypted = try item(response)
    let status = await storage.storeStatus()
    expect(status.entries) == 0
    let restored = OpenAIResponses { key }
    let history = try await replay(restored, item: encrypted)
    guard case .array(let messages) = history["messages"],
      case .object(let assistant) = messages.first
    else { throw OpenAIResponses.Failure.backend }
    expect(assistant["content"]) == .string("<think>\n\(phrase)\n</think>\nanswer")
    let second = try await buffered(storage, request: prepared)
    let other = try item(second)
    expect(other["encrypted_content"] == encrypted["encrypted_content"]) == false
  }

  func testEncryptedInputRejectsTamperingAndCrossModelOrKeyReplay() async throws {
    let storage = OpenAIResponses()
    let prepared = try await request(storage, store: true)
    let response = try await buffered(storage, request: prepared)
    let encrypted = try item(response)
    var wrongID = encrypted
    wrongID["id"] = .string("rs_unknown")
    var altered = encrypted
    guard case .string(let value) = encrypted["encrypted_content"] else {
      throw OpenAIResponses.Failure.backend
    }
    let suffix = value.dropFirst(6)
    let replacement = value.dropFirst(5).first == "a" ? "b" : "a"
    altered["encrypted_content"] = .string("lmd1." + replacement + suffix)
    for (server, item, model) in [
      (storage, wrongID, "tiny"), (storage, altered, "tiny"),
      (storage, encrypted, "other"), (OpenAIResponses(), encrypted, "tiny"),
    ] {
      do {
        _ = try await replay(server, item: item, model: model)
        fail("The broker accepted an invalid reasoning item.")
      } catch {
        guard case OpenAIResponses.Failure.invalid = error else { throw error }
      }
    }
  }

  func testReasoningPreservationReachesTheTemplateFromBothAdapters() async throws {
    let messages = """
      {"model":"tiny","messages":[{"role":"user","content":"Q"}],
       "context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]}}
      """
    let body = try AnthropicMessages.chatBody(Data(messages.utf8), countOnly: true)
    let translated = try JSONDecoder().decode(Fields.self, from: body)
    expect(translated["preserve_thinking"]) == .bool(true)
    let input = Data(#"{"model":"tiny","input":"Q","preserve_thinking":false}"#.utf8)
    let stored = try await OpenAIResponses().prepare(input)
    let response = try JSONDecoder().decode(Fields.self, from: stored.chatBody)
    expect(response["preserve_thinking"]) == .bool(false)
  }

  func testUnavailableKeyDoesNotReturnPlaintextOrRetainAResponse() async throws {
    let storage = OpenAIResponses { throw CocoaError(.fileReadCorruptFile) }
    let prepared = try await request(storage, store: true)
    let failure = try await buffered(storage, request: prepared, status: 503)
    expect(failure["error"] != nil) == true
    let status = await storage.storeStatus()
    expect(status.entries) == 0
  }

  func testStreamSealsOneItemForBothDoneAndStoredResponse() async throws {
    let storage = OpenAIResponses()
    let prepared = try await request(storage, store: true, stream: true)
    let payload = """
      data: {"choices":[{"delta":{"reasoning_content":"private fixture "}}]}

      data: {"choices":[{"delta":{"reasoning_content":"analysis","content":"answer"}}]}

      data: {"choices":[{"finish_reason":"stop"}]}


      """
    let source = AsyncThrowingStream<BackendStreamEvent, Error> { continuation in
      continuation.yield(.rawBytes(Data(payload.utf8)))
      continuation.finish()
    }
    let result = await storage.response(
      .streaming(
        statusCode: 200,
        contentType: "text/event-stream",
        events: source,
        appendDoneFrame: true,
        lifetimeToken: nil),
      for: prepared)
    guard case .streaming(_, _, let events, _, _) = result else {
      throw OpenAIResponses.Failure.backend
    }
    var frames: [Fields] = []
    for try await event in events {
      guard case .rawBytes(let bytes) = event else { throw OpenAIResponses.Failure.backend }
      let raw = try XCTUnwrap(String(data: bytes, encoding: .utf8))
      expect(raw).toNot(contain("private fixture"))
      expect(raw).toNot(contain("analysis"))
      expect(raw).toNot(contain("reasoning_summary"))
      let body = try XCTUnwrap(raw.components(separatedBy: "data: ").last)
      frames.append(try JSONDecoder().decode(Fields.self, from: Data(body.utf8)))
    }
    let finished = frames.filter { $0["type"] == .string("response.output_item.done") }
    expect(finished.map { $0["output_index"] }) == [.int(0), .int(1)]
    guard case .buffered(200, _, let bytes) = await storage.retrieve(prepared.id) else {
      throw OpenAIResponses.Failure.backend
    }
    let saved = try JSONDecoder().decode(Fields.self, from: bytes)
    let encrypted = try item(saved)
    expect(finished.first?["item"]) == .object(encrypted)
    expect(frames.last?["response"]) == .object(saved)
  }
}
