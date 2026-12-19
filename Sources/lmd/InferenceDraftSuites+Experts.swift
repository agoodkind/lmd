//
//  InferenceDraftSuites+Experts.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceDraftExperts")

extension InferenceDraftSuites {
  static let expertTimeout: TimeInterval = 120

  func experts() async throws {
    log.info("experts.checks_started")
    let model = "fixture/qwen35-streaming"
    var checks = InferenceChecks()
    try await checks.attempt("expert-catalog") { try discover(model, text: false) }
    try await checks.attempt("expert-reservations") { try await expertEstimates() }
    try await checks.attempt("expert-token-parity") {
      let resident = try await generatedExperts("resident")
      let streamed = try await generatedExperts("streamed")
      try check(resident == streamed, "Streaming changed the selected expert token sequence.")
    }
    for (target, format) in [(Self.moe, "int8"), (Self.qwen4, "nvfp4")] {
      try await checks.attempt(target) {
        let serial = try await ordinaryExperts(target, format: format, slots: 1)
        let parallel = try await ordinaryExperts(
          target, format: format, slots: Self.concurrentSlots)
        try check(
          serial == parallel,
          "Concurrent \(target) requests changed replies or duplicated the expert cache.")
      }
    }
    try checks.finish(at: context.evidence.appending(component: "expert-checks.json"))
  }

  private func expertEstimates() async throws {
    let folder = "qwen35-experts"
    let expected = try read(folder, "expected-expert-reservation")
    let resident = try await estimated(
      read(folder, "estimate-resident"), label: "estimate-resident", timeout: Self.expertTimeout)
    let streamed = try await estimated(
      read(folder, "estimate-streamed"), label: "estimate-streamed", timeout: Self.expertTimeout)
    try check(
      resident.dMap()["expert_streaming"] == nil, "The resident estimate includes streamed experts."
    )
    let storage = try streamed.dField("expert_streaming")
    let comparisons = [
      ("streamed_bytes", "streamedBytes"), ("cache_limit_bytes", "cacheLimitBytes"),
      ("workspace_bytes", "workspaceBytes"),
    ]
    for (key, reference) in comparisons {
      let actual = try storage.dInt(key)
      try check(
        actual > 0 && actual == expected.dInt(reference), "Unexpected Qwen3.5 expert \(key).")
    }
    try check(
      resident.dInt("model_bytes") - streamed.dInt("model_bytes") == storage.dInt("streamed_bytes"),
      "Resident weights differed by the wrong number of bytes.")
    try check(
      resident.dInt("total_bytes") != streamed.dInt("total_bytes"), "Identical expert reservations."
    )
    var total = 0
    let keys = [
      "model_bytes", "cache_bytes", "allocator_padding_bytes", "prompt_snapshot_bytes",
      "history_snapshot_bytes",
    ]
    for key in keys where try streamed.dMap()[key] != nil {
      total += try streamed.dInt(key)
    }
    total += try max(streamed.dInt("prefill_bytes"), streamed.dInt("decode_bytes"))
    total += try storage.dInt("cache_limit_bytes") + storage.dInt("workspace_bytes")
    try check(streamed.dInt("total_bytes") == total, "Streamed Qwen3.5 reservation did not add up.")
  }

  private func generatedExperts(_ mode: String) async throws -> [String] {
    let folder = "qwen35-experts"
    let body = try read(folder, "load-\(mode)")
    let unload = try read(folder, "unload")
    let label = "expert-\(mode)"
    return try await loaded(body, label, unload: unload, timeout: Self.expertTimeout) { _ in
      let reply = try await chat(
        read(folder, "chat-request"), label, timeout: Self.expertTimeout)
      let promptLength = 6
      let usage = try reply.dField("usage")
      let choice = try reply.dChoice()
      let tokens = try choice.dField("logprobs").dList("content").map { try $0.dString("token") }
      try check(
        usage.dInt("prompt_tokens") == promptLength
          && usage.dInt("completion_tokens") == Self.ordinaryLength
          && choice.dString("finish_reason") == "length" && tokens.count == Self.ordinaryLength,
        "Unexpected \(mode) Qwen3.5 token counts or log probabilities.")
      return tokens
    }
  }

  private func ordinaryExperts(_ model: String, format: String, slots: Int) async throws -> (
    [JSONValue], Int
  ) {
    let label = "ordinary-experts-\(format)-\(slots)"
    let load = loadBody(
      model,
      [
        "language_only": .bool(true), "stream_experts": .bool(true), "parallel": .int(slots),
        "kv_format": .string(format), "prefill_size": .int(Self.prefillStep),
      ])
    return try await loaded(load, label) { result in
      let config = try result.dField("load_config")
      let memory = try config.dField("memory_estimate")
      let experts = try memory.dField("expert_streaming")
      try check(
        experts.dInt("streamed_bytes") > 0 && memory.dInt("parallel") == slots
          && config.dField("chat").dMap()["speculation"] == nil,
        "Invalid \(label) expert load.")
      let limit = 9
      let requests = ["abc", "abcabc"].map { prompt($0, model: model, limit: limit) }
      let replies = try await pair(requests, parallel: slots > 1, label: label)
      let messages = try replies.map { reply in
        try check(
          reply.dField("usage").dInt("completion_tokens") == limit,
          "Incomplete \(label) generation.")
        return try reply.dChoice().dField("message")
      }
      return (messages, try experts.dInt("cache_limit_bytes"))
    }
  }
}
