//
//  InferenceDraftSuites+MTP.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceDraftMTP")

extension InferenceDraftSuites {
  func predict() async throws {
    log.info("prediction.checks_started")
    var checks = InferenceChecks()
    try await checks.attempt("native-mtp-catalog") { try discover(Self.prediction) }
    for format in [nil, "bf16", "int8"] {
      try await checks.attempt("parallel-mtp-\(format ?? "native")") {
        let serial = try await parallelPrediction(format, slots: 1)
        let batched = try await parallelPrediction(format, slots: Self.concurrentSlots)
        try check(
          serial == batched && serial == ["AAAAAAAA", "AAAAAAAA"],
          "MTP changed the mixed-prompt replies.")
      }
    }
    for streamed in [false, true] {
      for format in ["bf16", "int8"] {
        try await checks.attempt("stored-mtp-\(format)-\(streamed)") {
          try await storedPrediction(format, streamed: streamed)
        }
      }
      try await checks.attempt("turbo-mtp-\(streamed)") { try await turboPrediction(streamed) }
    }
    try await checks.attempt("mtp-expert-parity") {
      let resident = try await expertPrediction(false)
      let streamed = try await expertPrediction(true)
      try check(resident == streamed, "Streaming experts changed the MTP output or counts.")
    }
    try await checks.attempt("native-mtp-restart") { try await nativePrediction() }
    try await checks.attempt("gguf-mtp") { try await ggufPrediction() }
    try checks.finish(at: context.evidence.appending(component: "mtp-checks.json"))
  }

  private func parallelPrediction(_ format: String?, slots: Int) async throws -> [String] {
    let label = "parallel-mtp-\(format ?? "native")-\(slots)"
    var options: [String: JSONValue] = [
      "parallel": .int(slots), "language_only": .bool(true), "speculation": .string("mtp"),
      "prefill_size": .int(Self.prefillStep),
    ]
    if let format { options["kv_format"] = .string(format) }
    return try await loaded(loadBody(Self.prediction, options), label) { _ in
      let requests = ["A", "Hello"].map { prompt($0, model: Self.prediction) }
      let replies = try await pair(requests, parallel: slots > 1, label: label)
      return try replies.map { reply in
        try check(reply.dField("timings").dInt("draft_n") > 0, "Missing proposals for \(label).")
        return try reply.dContent()
      }
    }
  }

  private func storedPrediction(_ format: String, streamed: Bool) async throws {
    let label = "stored-mtp-\(format)-\(streamed)"
    let model = streamed ? Self.moe : Self.prediction
    let load = try read("native-mtp", "load-request", model: model).dOptions([
      "kv_format": .string(format), "stream_experts": .bool(streamed),
      "parallel": .int(Self.concurrentSlots),
    ])
    let request = try read("native-mtp", "chat-request", model: model)
    let replies = try await restart(load, chat: request, label: label)
    let prefix = 3
    try restored(replies[1], count: prefix, label: label)
    try check(
      replies[0].dField("choices") == replies[1].dField("choices"),
      "\(label) changed after disk restart.")
    try check(replies[1].dField("timings").dInt("draft_n") > 0, "\(label) omitted draft tokens.")
  }

  private func turboPrediction(_ streamed: Bool) async throws {
    let label = "turbo-mtp-\(streamed)"
    let model = streamed ? "fixture/mtp-turbo-experts" : "fixture/mtp-turbo"
    let precision = 3
    let prefix = 64
    let load = try read("native-mtp", "load-request", model: model).dOptions([
      "prefill_size": .int(prefix), "turbo_kv_bits": .int(precision),
      "stream_experts": .bool(streamed),
      "parallel": .int(Self.concurrentSlots),
    ])
    var fields = try read("native-mtp", "chat-request", model: model).dMap()
    let longPrompt = String(repeating: "A", count: Self.turboLength)
    fields["temperature"] = .int(0)
    fields["messages"] = try prompt(longPrompt, model: model).dField("messages")
    let replies = try await restart(load, chat: .object(fields), label: label)
    let threshold = 8_192
    for reply in replies {
      try check(
        reply.dField("usage").dInt("prompt_tokens") > threshold
          && reply.dField("timings").dInt("draft_n") > 0 && reply.dContent() == "AAAAAAAA",
        "\(label) did not complete the compressed request with the reference reply.")
    }
    try restored(replies[1], count: prefix, label: label)
  }

  private func expertPrediction(_ streamed: Bool) async throws -> (JSONValue, [Int]) {
    let label = "mtp-experts-\(streamed)"
    let load = loadBody(
      Self.moe,
      [
        "speculation": .string("mtp"), "language_only": .bool(true),
        "stream_experts": .bool(streamed), "parallel": .int(1),
      ])
    return try await loaded(load, label) { result in
      let memory = try result.dField("load_config").dField("memory_estimate")
      try check(memory.dInt("draft_cache_bytes") > 0, "\(label) omitted the prediction cache.")
      if streamed {
        try check(
          memory.dField("expert_streaming").dInt("streamed_bytes") > 0,
          "Missing streamed MTP experts.")
      }
      let reply = try await chat(prompt("Hello", model: Self.moe), label)
      let timing = try reply.dField("timings")
      let counts = try ["draft_n", "draft_n_accepted", "predicted_n"].map { try timing.dInt($0) }
      try check(
        counts[0] > 0 && counts.last == Self.ordinaryLength, "Missing MTP generation for \(label).")
      return (try reply.dChoice().dField("message"), counts)
    }
  }

  private func nativePrediction() async throws {
    let body = try read("native-mtp", "load-request", model: Self.prediction)
    let chat = try read("native-mtp", "chat-request", model: Self.prediction)
    let expected = try read("native-mtp", "restart-expected")
    let replies = try await restart(body, chat: chat, label: "native-mtp")
    for reply in replies {
      try check(
        reply.dContent() == expected.dString("content"), "Native MTP returned an unexpected reply.")
      for key in ["predicted_n", "draft_n", "draft_n_accepted"] {
        try check(
          reply.dField("timings").dInt(key) == expected.dInt(key), "Native MTP changed \(key).")
      }
    }
    let cold = try replies[0].dPrefix()
    let warm = try replies[1].dPrefix()
    try check(
      cold.dInt("cached_tokens") == expected.dInt("cold_cached_tokens")
        && warm.dInt("cached_tokens") == expected.dInt("warm_cached_tokens")
        && warm.dString("state_source") == expected.dString("warm_state_source"),
      "Native MTP did not restore the expected prefix after unloading.")
  }

  private func ggufPrediction() async throws {
    let ids = try catalog.map { try $0.dString("id") }.filter { identifier in
      URL(fileURLWithPath: identifier).lastPathComponent == "qwen35-moe-mtp.gguf"
    }
    guard ids.count == 1, let model = ids.first else {
      throw DraftFailure("Expected one GGUF MTP target.")
    }
    try discover(model)
    let reference = try read("gguf-mtp", "reference")
    let resident = try await ggufReply(model, streamed: false, expected: reference)
    let streamed = try await ggufReply(model, streamed: true, expected: reference)
    try check(
      resident == streamed, "Expert streaming changed GGUF MTP proposal or acceptance counts.")
  }

  private func ggufReply(_ model: String, streamed: Bool, expected: JSONValue) async throws -> [Int]
  {
    let label = streamed ? "gguf-mtp-streamed" : "gguf-mtp-resident"
    let load = loadBody(
      model,
      [
        "speculation": .string("mtp"), "language_only": .bool(true),
        "stream_experts": .bool(streamed), "parallel": .int(1),
      ])
    return try await loaded(load, label) { result in
      let memory = try result.dField("load_config").dField("memory_estimate")
      let bytes = try expected.dInt(streamed ? "streamed" : "resident")
      try check(
        memory.dInt("model_bytes") == bytes && memory.dInt("draft_cache_bytes") > 0,
        "\(label) did not reserve the expected weights and prediction cache.")
      if streamed {
        try check(
          memory.dField("expert_streaming").dInt("streamed_bytes") == expected.dInt("expert_bytes"),
          "Incorrect GGUF expert storage.")
      }
      let promptLength = 3
      let limit = 6
      let reply = try await chat(prompt("ABC", model: model, limit: limit), label)
      let timing = try reply.dField("timings")
      try check(
        reply.dContent() == expected.dString("content")
          && reply.dField("usage").dInt("prompt_tokens") == promptLength
          && timing.dInt("predicted_n") == limit && timing.dInt("draft_n") > 0,
        "\(label) did not verify the exported six-token continuation.")
      return [try timing.dInt("draft_n"), try timing.dInt("draft_n_accepted")]
    }
  }
}
