//
//  InferenceMediaChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceMediaChecks")

struct InferenceMediaChecks {
  private static let omni = "fixture/d1-omni"
  private static let audioModel = "lmd-fixtures/d1-lfm3-omni"
  private static let ocr = "fixture/deepseek-ocr2"
  private static let unlimited = "fixture/unlimited-ocr-base"
  private static let glm = "fixture/glm45v-moe"
  private static let decisions = "/v1/decisions"
  private static let invalidStatus = 400
  private static let tolerance = 1e-5

  let context: InferenceContext

  static func run(context: InferenceContext) async throws {
    let suite = Self(context: context)
    let result = try await context.request("/v1/models", label: "media-catalog")
    let catalog = try result.dList("data")
    var checks = InferenceChecks()
    try await checks.attempt(Self.omni) {
      try suite.discover(Self.omni, features: ["text", "vision", "audio"], in: catalog)
      try await suite.omniDecisions()
    }
    try await checks.attempt(Self.audioModel) {
      try suite.discover(Self.audioModel, features: ["text", "audio"], in: catalog)
      try await suite.audioDecisions()
    }
    try await checks.attempt(Self.ocr) {
      try suite.discover(Self.ocr, features: ["text", "vision"], in: catalog)
      try await suite.ocrCrops()
    }
    try await checks.attempt(Self.unlimited) {
      try suite.discover(Self.unlimited, features: ["vision"], in: catalog)
      try await suite.unlimitedOCR()
    }
    try await checks.attempt(Self.glm) {
      try suite.discover(Self.glm, features: ["text", "vision"], in: catalog)
      try await suite.visualChat()
    }
    try await checks.attempt("compressed-vision") {
      try await InferenceVisionChecks(context: context).run()
    }
    try checks.finish(at: context.evidence.appending(component: "media-checks.json"))
    log.notice("media.models_verified")
  }

  private func discover(_ model: String, features: [String], in catalog: [JSONValue]) throws {
    guard let entry = try catalog.first(where: { try $0.dString("id") == model }) else {
      throw InferenceFailure("Missing \(model) in the broker catalog.")
    }
    try context.require(
      entry.dString("kind") == "chat", "Expected a chat checkpoint for \(model).")
    let capabilities = try entry.dField("capabilities")
    for key in features {
      try context.require(
        capabilities.dField(key) == .bool(true), "\(model) did not advertise \(key).")
    }
  }

  private func fixture(_ path: String, model: String? = nil) throws -> JSONValue {
    let file = context.fixtures.appending(path: path + ".json")
    let body = try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: file))
    guard let model else { return body }
    var fields = try body.dMap()
    fields["model"] = .string(model)
    return .object(fields)
  }

  private func predicate(_ reply: JSONValue, name: String) throws -> Double {
    let answers = try reply.dList("answers")
    guard try reply.dString("object") == "decision", answers.count == 1,
      let answer = answers.first, try answer.dString("name") == name,
      try answer.dString("type") == "predicate"
    else { throw InferenceFailure("Expected one \(name) predicate.") }
    return try number(answer.dField("probability"))
  }

  private func number(_ value: JSONValue) throws -> Double {
    switch value {
    case .int(let integer): return Double(integer)
    case .double(let probability): return probability
    default: throw InferenceFailure("Expected a numeric decision score.")
    }
  }

  private func omniDecisions() async throws {
    let text = try fixture("omni/text-request", model: Self.omni)
    let image = try fixture("omni/image-request", model: Self.omni)
    let audio = try fixture("omni/audio-request", model: Self.omni)
    guard let imageMessage = try image.dList("input").first,
      let audioMessage = try audio.dList("input").first,
      let picture = try imageMessage.dList("content").first,
      let question = try imageMessage.dList("content").last,
      let sound = try audioMessage.dList("content").first
    else { throw InferenceFailure("The D1 Omni fixtures need image, text and audio content.") }
    func combined(_ parts: [JSONValue]) throws -> JSONValue {
      var body = try image.dMap()
      body["input"] = .array([.object(["role": .string("user"), "content": .array(parts)])])
      return .object(body)
    }
    let repeated = try combined([picture, question, picture])
    for (name, request) in [
      ("text", text), ("image", image), ("audio", audio), ("two-images", repeated),
    ] {
      let reply = try await context.request(Self.decisions, label: "omni-\(name)", body: request)
      let usage = try reply.dField("usage")
      let score = try predicate(reply, name: "match")
      try context.require(
        (0...1).contains(score) && usage.dInt("input_tokens") > 0
          && usage.dInt("output_tokens") == 0,
        "Unexpected \(name) predicate score or token usage.")
    }
    let rejected = try await context.request(
      Self.decisions,
      label: "omni-image-with-audio",
      body: combined([picture, sound, question]),
      status: Self.invalidStatus)
    try context.require(
      rejected.dField("error").dString("type") == "invalid_request_error",
      "D1 Omni did not reject combined image and audio input.")
  }

  private func audioDecisions() async throws {
    let reference = try fixture("omni-lfm3/expected")
    let reply = try await context.request(
      Self.decisions, label: "d1-lfm3-omni-audio", body: fixture("omni-lfm3/decisions"))
    let score = try predicate(reply, name: "sound")
    let expected = try number(reference.dField("decisions_probability"))
    let usage = try reply.dField("usage")
    try context.require(
      abs(score - expected) <= Self.tolerance
        && usage.dInt("input_tokens") == reference.dInt("input_tokens")
        && usage.dInt("output_tokens") == reference.dInt("output_tokens"),
      "D1 Omni 2B did not match the offline score and token counts.")
    let rejected = try await context.request(
      Self.decisions,
      label: "d1-lfm3-omni-mixed",
      body: fixture("omni-lfm3/decisions-mixed"),
      status: reference.dInt("decisions_mixed_status"))
    let failure = try rejected.dField("error")
    try context.require(
      failure.dString("type") == "invalid_request_error"
        && failure.dString("message") == reference.dString("decisions_mixed_message"),
      "D1 Omni 2B returned an unexpected mixed-modality error.")
  }

  private func tokenCount(_ request: JSONValue, label: String, output: ClosedRange<Int>)
    async throws -> Int
  {
    let reply = try await context.request("/v1/chat/completions", label: label, body: request)
    let usage = try reply.dField("usage")
    let count = try usage.dInt("prompt_tokens")
    try context.require(
      reply.dString("object") == "chat.completion" && reply.dList("choices").count == 1
        && count > 0 && output.contains(usage.dInt("completion_tokens")),
      "Unexpected chat response or token counts for \(label).")
    return count
  }

  private func ocrCrops() async throws {
    let maximum = 2
    let expectedDelta = 288
    let full = try await tokenCount(
      fixture("ocr2/global-request", model: Self.ocr), label: "ocr2-global", output: 0...maximum)
    let local = try await tokenCount(
      fixture("ocr2/local-request", model: Self.ocr), label: "ocr2-local", output: 0...maximum)
    try context.require(
      local - full == expectedDelta,
      "OCR2 crops added \(local - full) tokens. Expected \(expectedDelta).")
  }

  private func unlimitedOCR() async throws {
    let base = 13
    let crop = 16
    let limit = 3
    for (mode, expected) in [("base", base), ("crop", crop)] {
      let body = try fixture("unlimited-crops/\(mode)-chat-request", model: Self.unlimited)
      let actual = try await tokenCount(body, label: "unlimited-ocr-\(mode)", output: 1...limit)
      try context.require(actual == expected, "Unexpected Unlimited-OCR \(mode) prompt length.")
    }
  }

  private func visualChat() async throws {
    let text = 2
    let image = 8
    for (name, expected) in [("text", text), ("image", image)] {
      let body = try fixture("glm45/\(name)-request", model: Self.glm)
      let limit = try body.dInt("max_tokens")
      try context.require(limit > 0, "The GLM-4.5V output limit must be positive.")
      let actual = try await tokenCount(body, label: "glm45v-\(name)", output: 1...limit)
      try context.require(
        actual == expected, "GLM-4.5V returned an unexpected \(name) prompt length.")
    }
  }
}
