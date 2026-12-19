//
//  InferenceDraftSuites.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceDraftSuites")

struct DraftFailure: LocalizedError {
  let errorDescription: String?

  init(_ reason: String) { errorDescription = reason }
}

// MARK: - JSONValue

extension JSONValue {
  func dMap() throws -> [String: JSONValue] {
    guard case .object(let fields) = self else { throw DraftFailure("Expected a JSON object.") }
    return fields
  }

  func dField(_ key: String) throws -> JSONValue {
    guard let value = try dMap()[key] else { throw DraftFailure("Missing \(key).") }
    return value
  }

  func dInt(_ key: String) throws -> Int {
    guard case .int(let number) = try dField(key) else {
      throw DraftFailure("Expected integer \(key).")
    }
    return number
  }

  func dString(_ key: String) throws -> String {
    guard case .string(let text) = try dField(key) else {
      throw DraftFailure("Expected string \(key).")
    }
    return text
  }

  func dList(_ key: String) throws -> [JSONValue] {
    guard case .array(let items) = try dField(key) else {
      throw DraftFailure("Expected array \(key).")
    }
    return items
  }

  func dChoice() throws -> JSONValue {
    guard let choice = try dList("choices").first else {
      throw DraftFailure("Missing completion choice.")
    }
    return choice
  }

  func dContent() throws -> String { try dChoice().dField("message").dString("content") }

  func dPrefix() throws -> JSONValue { try dField("usage").dField("prompt_tokens_details") }

  func dOptions(_ changes: [String: JSONValue]) throws -> JSONValue {
    var fields = try dMap()
    fields["chat"] = .object(
      try dField("chat").dMap().merging(changes) { _, replacement in replacement })
    return .object(fields)
  }
}

// MARK: - InferenceDraftSuites

struct InferenceDraftSuites: Sendable {
  static func run(_ suite: String, context: InferenceContext) async throws {
    log.info("draft_checks.started suite=\(suite, privacy: .public)")
    let timeout = suite == "experts" ? expertTimeout : InferenceContext.requestTimeout
    let response = try await context.request(
      "/v1/models", label: "\(suite)-catalog", timeout: timeout)
    let checks = InferenceDraftSuites(context: context, catalog: try response.dList("data"))
    switch suite {
    case "draft": try await checks.drafts()
    case "mtp": try await checks.predict()
    case "experts": try await checks.experts()
    default: throw DraftFailure("Unknown draft suite \(suite).")
    }
  }

  let context: InferenceContext
  let catalog: [JSONValue]

  static let concurrentSlots = 2
  static let prefillStep = 4
  static let diskQuota = 8
  static let turboLength = 8_200
  static let qwen4 = "fixture/qwen4-dflash2-target"
  static let paired = "fixture/paired-target"
  static let assistant = "fixture/paired-draft"
  static let moe = "fixture/mtp-experts"
  static let prediction = "fixture/native-mtp-target"
  static let load = "/api/v1/models/load"
  static let ordinaryLength = 8
  static let successStatus = 202
  static let invalidStatus = 400

  func check(_ valid: Bool, _ message: String) throws {
    try context.require(valid, message)
  }

  func discover(_ identifier: String, text: Bool = true) throws {
    guard let entry = try catalog.first(where: { try $0.dString("id") == identifier }) else {
      throw DraftFailure("Missing \(identifier) from the broker catalog.")
    }
    try check(entry.dString("kind") == "chat", "Expected a chat model for \(identifier).")
    if text {
      try check(
        entry.dField("capabilities").dField("text") == .bool(true),
        "Missing text support for \(identifier).")
    }
  }

  func read(_ directory: String, _ name: String, model: String? = nil) throws -> JSONValue {
    let path = context.fixtures.appending(path: directory).appending(path: name + ".json")
    let value = try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: path))
    guard let model else { return value }
    var fields = try value.dMap()
    fields["model"] = .string(model)
    return .object(fields)
  }

  func loadBody(_ model: String, _ options: [String: JSONValue]) -> JSONValue {
    .object(["model": .string(model), "echo_load_config": .bool(true), "chat": .object(options)])
  }

  func prompt(_ text: String, model: String, limit: Int = ordinaryLength) -> JSONValue {
    .object([
      "model": .string(model), "max_tokens": .int(limit), "temperature": .int(0),
      "ignore_eos": .bool(true),
      "messages": .array([.object(["role": .string("user"), "content": .string(text)])]),
    ])
  }

  func chat(
    _ body: JSONValue, _ label: String, timeout: TimeInterval = InferenceContext.requestTimeout
  ) async throws -> JSONValue {
    try await context.request("/v1/chat/completions", label: label, body: body, timeout: timeout)
  }

  func pair(_ bodies: [JSONValue], parallel: Bool, label: String) async throws -> [JSONValue] {
    guard bodies.count == Self.concurrentSlots else {
      throw DraftFailure("Provide two requests for \(label).")
    }
    if parallel {
      async let first = chat(bodies[0], "\(label)-0")
      async let second = chat(bodies[1], "\(label)-1")
      return try await [first, second]
    }
    return try await [chat(bodies[0], "\(label)-0"), chat(bodies[1], "\(label)-1")]
  }

  func loaded<Result>(
    _ body: JSONValue,
    _ label: String,
    unload: JSONValue? = nil,
    timeout: TimeInterval = InferenceContext.requestTimeout,
    perform: (JSONValue) async throws -> Result
  ) async throws -> Result {
    let model = try body.dString("model")
    let release = unload ?? .object(["model": .string(model)])
    let data = try await context.exchange(
      Self.load, label: "\(label)-load", body: body, status: Self.successStatus, timeout: timeout)
    func close() async throws {
      _ = try await context.request(
        "/api/v1/models/unload", label: "\(label)-unload", body: release, timeout: timeout)
    }
    let result: Result
    do {
      let loaded = try JSONDecoder().decode(JSONValue.self, from: data)
      try check(
        loaded.dString("status") == "loaded", "The broker did not load \(model) for \(label).")
      result = try await perform(loaded)
    } catch {
      let failure = error
      do { try await close() } catch {
        throw DraftFailure(
          "\(label) failed. \(failure.localizedDescription) Unload failed. \(error.localizedDescription)"
        )
      }
      throw DraftFailure("\(label) failed. \(error.localizedDescription)")
    }
    try await close()
    return result
  }

  func restart(
    _ body: JSONValue,
    chat request: JSONValue,
    label: String,
    warmBody: JSONValue? = nil,
    validate: ((JSONValue) throws -> Void)? = nil
  ) async throws -> [JSONValue] {
    var replies: [JSONValue] = []
    for (mode, selection) in [("cold", body), ("warm", warmBody ?? body)] {
      let name = "\(label)-\(mode)"
      let reply = try await loaded(selection, name) { result in
        try validate?(result.dField("load_config"))
        return try await chat(request, "\(name)-chat")
      }
      replies.append(reply)
    }
    return replies
  }

  func restored(_ reply: JSONValue, count: Int, label: String) throws {
    let details = try reply.dPrefix()
    try check(
      details.dInt("cached_tokens") == count && details.dString("state_source") == "disk",
      "\(label) did not restore \(count) tokens from disk.")
  }

  func estimated(
    _ body: JSONValue, label: String, timeout: TimeInterval = InferenceContext.requestTimeout
  ) async throws -> JSONValue {
    let reply = try await context.request(Self.load, label: label, body: body, timeout: timeout)
    let memory = try reply.dField("memory_estimate")
    try check(
      reply.dString("status") == "estimated" && reply.dField("can_load") == .bool(true)
        && reply.dInt("reservation_bytes") == memory.dInt("total_bytes"),
      "\(label) did not admit the expected reservation.")
    return memory
  }
}
