//
//  InferenceLifecycleChecksCoreML.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceCoreML")

struct InferenceLifecycleChecksCoreML {
  private static let model = "fixture/qwen2-coreml-prefill"
  private let client: InferenceDraftSuites
  private let path: String
  private let expected: JSONValue
  private let request: JSONValue

  init(context: InferenceContext, broker: InferenceBroker) throws {
    let input = InferenceDraftSuites(context: context, catalog: [])
    client = input
    path = broker.catalog.appending(path: Self.model).resolvingSymlinksInPath().path
    expected = try input.read("coreml", "expected")
    request = try input.read("coreml", "chat-request")
    try input.check(request.dString("model") == Self.model, "Unexpected Core ML chat model.")
  }

  func run() async throws {
    let monolithic = try client.read("coreml", "load-monolithic")
    var native = try monolithic.dMap()
    var options = try monolithic.dField("chat").dMap()
    options.removeValue(forKey: "prefill_backend")
    native["chat"] = .object(options)
    let reference = try await coldChat("native", .object(native), backend: nil)
    for (name, backend) in [("monolithic", "coreml"), ("split", "coreml_split")] {
      let load = try client.read("coreml", "load-\(name)")
      let result = try await coldChat(name, load, backend: .string(backend))
      try client.check(result == reference, "Core ML \(name) differs from native Qwen2.")
    }
  }

  private func coldChat(_ name: String, _ body: JSONValue, backend: JSONValue?) async throws
    -> JSONValue
  {
    let label = "coreml-prefill-\(name)"
    try client.check(body.dString("model") == Self.model, "Unexpected model for \(label).")
    try client.check(
      body.dField("chat").dMap()["prefill_backend"] == backend, "Invalid backend for \(label).")
    let previous = try childEvents()
    let data = try await client.context.exchange(
      InferenceDraftSuites.load,
      label: "\(label)-load",
      body: body,
      status: InferenceDraftSuites.successStatus)
    var instance: JSONValue?
    let reply = try await withInferenceModel(label) {
      let loaded = try JSONDecoder().decode(JSONValue.self, from: data)
      instance = try loaded.dField("instance_id")
      try client.check(loaded.dString("status") == "loaded", "The broker did not load \(label).")
      let options = try loaded.dField("load_config").dField("chat").dMap()
      try client.check(options["prefill_backend"] == backend, "Unexpected backend for \(label).")
      let port = try await childPort(previous, label: label)
      let response = try await client.chat(request, "\(label)-chat")
      let reply = try verifyReply(response, label)
      let warm = try await client.chat(request, "\(label)-warm-chat")
      try client.check(
        verifyReply(warm, label) == reply && warm.dPrefix().dInt("cached_tokens") > 0,
        "\(label) did not reuse the prompt.")
      try await verifyHealth(port, label: label, enabled: backend != nil)
      return reply
    } unload: {
      try await unload(label, instance: instance)
    }
    log.notice("coreml.verified mode=\(name, privacy: .public)")
    return reply
  }

  private func verifyReply(_ reply: JSONValue, _ label: String) throws -> JSONValue {
    try client.check(reply.dList("choices").count == 1, "Expected a single choice for \(label).")
    let choice = try reply.dChoice()
    try client.check(
      choice.dString("finish_reason") == expected.dString("finish_reason"),
      "Unexpected finish reason for \(label).")
    let usage = try reply.dField("usage")
    for key in ["prompt_tokens", "completion_tokens"] {
      try client.check(usage.dInt(key) == expected.dInt(key), "Incorrect \(key) for \(label).")
    }
    let message = try choice.dField("message")
    try client.check(
      message.dString("role") == "assistant", "Missing assistant reply for \(label).")
    return message
  }

  private func verifyHealth(_ port: UInt16, label: String, enabled: Bool) async throws {
    let route = try expected.dString("native_health_path")
    guard route == "/health", let url = URL(string: "http://localhost:\(port)") else {
      throw InferenceFailure("Invalid SwiftLM health endpoint for \(label).")
    }
    let child = InferenceContext(
      fixtures: client.context.fixtures, endpoint: url, evidence: client.context.evidence)
    let health = try await child.request(route, label: "\(label)-native-health")
    try client.check(health.dString("status") == "ok", "Unhealthy SwiftLM child for \(label).")
    try client.check(health.dString("model") == path, "Incorrect SwiftLM model for \(label).")
    let prefill = try health.dField("coreml_prefill")
    try client.check(
      prefill.dField("enabled") == .bool(enabled), "Unexpected Core ML state for \(label).")
    if enabled {
      for (key, value) in try expected.dField("coreml_prefill").dMap() {
        try client.check(prefill.dField(key) == value, "Wrong prefill counter \(key) for \(label).")
      }
    }
  }

  private func unload(_ label: String, instance: JSONValue?) async throws {
    let response = try await client.context.request(
      "/api/v1/models/unload",
      label: "\(label)-unload",
      body: .object(["model": .string(Self.model)]))
    let ids = try response.dList("model_ids")
    guard try response.dString("status") == "unloaded", ids.count == 1, let id = ids.first else {
      throw InferenceFailure("Expected a single unloaded model for \(label).")
    }
    let result = try await client.context.request(
      "/swiftlmd/loaded", label: "\(label)-after-unload")
    for entry in try result.dList("models") {
      let fields = try entry.dMap()
      let catalogMatch = instance.map { fields["catalog_id"] == $0 } ?? false
      try client.check(
        entry.dField("model_id") != id && !catalogMatch,
        "The broker still lists \(label) after unload.")
    }
  }

  private var prefix: String { "chat.loaded model=\(path) child_port=" }

  private func childEvents() throws -> [JSONValue] {
    log.debug("coreml.reading_events path=\(path, privacy: .public)")
    let encoder = JSONEncoder()
    encoder.outputFormatting = .withoutEscapingSlashes
    guard let quoted = String(bytes: try encoder.encode(prefix), encoding: .utf8) else {
      throw InferenceFailure("Could not encode the isolated model log predicate.")
    }
    let predicate = """
      subsystem == "io.goodkind.lmd" AND category == "ChatHost" AND eventMessage BEGINSWITH \(quoted)
      """
    let data = try InferenceProcess.run(
      URL(fileURLWithPath: "/usr/bin/log"),
      ["show", "--style", "json", "--last", "5m", "--predicate", predicate])
    let events = try JSONDecoder().decode([JSONValue].self, from: data)
    return try events.filter { event in
      guard case .string(let message) = try event.dMap()["eventMessage"] else { return false }
      return message.hasPrefix(prefix)
    }
  }

  private func childPort(_ previous: [JSONValue], label: String) async throws -> UInt16 {
    log.info("coreml.awaiting_child label=\(label, privacy: .public)")
    let clock = ContinuousClock()
    let timeout = 15
    let interval = 250
    let deadline = clock.now + .seconds(timeout)
    for await _ in InferenceProcess.ticks(every: .milliseconds(interval)) {
      let events = try childEvents().filter { !previous.contains($0) }
      try client.check(events.count <= 1, "More than one SwiftLM child started for \(label).")
      if let event = events.first {
        let value = try event.dString("eventMessage").dropFirst(prefix.count)
        guard let port = UInt16(value), port > 0 else {
          throw InferenceFailure("Invalid SwiftLM child port for \(label).")
        }
        let output = client.context.evidence.appending(path: "\(label)-child-event.json")
        try JSONEncoder().encode(event).write(to: output, options: .atomic)
        return port
      }
      if clock.now >= deadline { break }
    }
    try Task.checkCancellation()
    throw InferenceFailure("Missing SwiftLM child load notice for \(label).")
  }
}
