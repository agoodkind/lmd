//
//  InferenceDraftSuites+Pairs.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceDraftPairs")

extension InferenceDraftSuites {
  private static let diskStep = 128

  func standard() async throws {
    log.info("draft.pairs_started")
    var checks = InferenceChecks()
    try await checks.attempt("paired-target-catalog") { try discover(Self.paired) }
    for format in ["bf16", "int8"] {
      try await checks.attempt("stored-batch-\(format)") {
        let serial = try await stored(format, slots: 1)
        let concurrent = try await stored(format, slots: Self.concurrentSlots)
        try check(serial == concurrent, "Qwen2 \(format) batching changed the replies.")
      }
    }
    for format in [nil, "bf16", "int8"] {
      try await checks.attempt("paired-restart-\(format ?? "native")") {
        try await prefix(format: format)
      }
    }
    let shortLength = 80
    let narrow = 4
    let wide = 8
    let precision = 3.5
    try await checks.attempt("affine-4") {
      try await packed("affine-4", precision: ["kv_bits": .int(narrow)], length: shortLength)
    }
    try await checks.attempt("affine-8") {
      try await packed("affine-8", precision: ["kv_bits": .int(wide)], length: shortLength)
    }
    try await checks.attempt("turbo-3.5") {
      try await packed(
        "turbo-3.5", precision: ["turbo_kv_bits": .double(precision)], length: Self.turboLength)
    }
    try await checks.attempt("active-disk-attention") { try await activeParity() }
    try checks.finish(at: context.evidence.appending(component: "paired-draft-checks.json"))
  }

  private func activeParity() async throws {
    let baseline = try await active(slots: 1, paired: false)
    let concurrent = try await active(slots: Self.concurrentSlots, paired: false)
    let speculative = try await active(slots: Self.concurrentSlots, paired: true)
    try check(
      concurrent == baseline, "Concurrent requests with active disk attention changed output.")
    try check(speculative == baseline, "Speculation with active disk attention changed output.")
  }

  private func stored(_ format: String, slots: Int) async throws -> [JSONValue] {
    let name = "stored-\(format)-\(slots)"
    let load = loadBody(
      Self.paired,
      [
        "kv_format": .string(format), "parallel": .int(slots),
        "prefill_size": .int(Self.prefillStep),
      ])
    return try await loaded(load, name) { _ in
      let bodies = ["Hello.", "Hello hello. Keep this exact prefix."].map { text in
        prompt(text, model: Self.paired)
      }
      let replies = try await pair(bodies, parallel: slots > 1, label: name)
      return try replies.map { reply in
        try check(
          reply.dField("usage").dInt("completion_tokens") == Self.ordinaryLength,
          "Short \(name) reply.")
        return try reply.dChoice().dField("message")
      }
    }
  }

  private func prefix(format: String?) async throws {
    let label = "standard-draft-\(format ?? "native")"
    let quota = 4
    let prefixLength = 8
    let completion = 6
    var options: [String: JSONValue] = [
      "draft_model": .string(Self.assistant), "parallel": .int(1),
      "prompt_cache_disk_mb": .int(quota), "prefill_size": .int(prefixLength),
    ]
    if let format { options["kv_format"] = .string(format) }
    let load = loadBody(Self.paired, options)
    let warm = try load.dOptions(["parallel": .int(Self.concurrentSlots)])
    let request = prompt(
      "Hello hello hello. Keep this exact prefix.", model: Self.paired, limit: completion)
    let replies = try await restart(load, chat: request, label: label, warmBody: warm) { config in
      let memory = try config.dField("memory_estimate")
      if let format {
        let width = format == "bf16" ? UInt16.bitWidth : UInt8.bitWidth
        try self.check(
          memory.dInt("kv_bits") == width && memory.dInt("cache_bytes") > 0
            && memory.dInt("cache_bytes") == memory.dInt("draft_cache_bytes"),
          "\(label) did not reserve matching caches.")
      }
    }
    try check(replies[0].dPrefix().dInt("cached_tokens") == 0, "\(label) reused a cold prefix.")
    try restored(replies[1], count: prefixLength, label: label)
    for reply in replies {
      let timing = try reply.dField("timings")
      try check(
        timing.dInt("predicted_n") == completion && timing.dInt("draft_n") > 0,
        "\(label) did not complete generation with draft proposals.")
    }
    try check(
      replies[0].dField("choices") == replies[1].dField("choices"),
      "\(label) changed after restart.")
  }

  private func packed(_ mode: String, precision: [String: JSONValue], length: Int) async throws {
    let model = "fixture/packed-target"
    let text = String(repeating: "A", count: length)
    let inputs = [text, text + "BBB"]
    let requests = inputs.map { prompt($0, model: model) }
    var baseline: [JSONValue]?
    let boundary = 64
    for slots in [1, Self.concurrentSlots] {
      let label = "paired-\(mode)-\(slots)"
      var options = precision
      options["draft_model"] = .string("fixture/native-draft")
      options["parallel"] = .int(slots)
      options["prompt_cache_disk_mb"] = .int(Self.diskQuota)
      options["prefill_size"] = .int(Self.diskStep)
      let replies = try await loaded(loadBody(model, options), label) { result in
        let estimate = try result.dField("load_config").dField("memory_estimate")
        let target = try estimate.dInt("cache_bytes")
        let draft = try estimate.dInt("draft_cache_bytes")
        try check(target > 0 && draft > 0, "\(label) did not reserve both caches.")
        if precision["kv_bits"] != nil {
          try check(target < draft, "\(label) did not reserve a smaller target cache.")
        }
        return try await pair(requests, parallel: slots > 1, label: label)
      }
      let messages = try replies.enumerated().map { index, reply in
        let template = 19
        let usage = try reply.dField("usage")
        try check(
          usage.dInt("prompt_tokens") == inputs[index].utf8.count + template
            && usage.dInt("completion_tokens") == Self.ordinaryLength
            && reply.dField("timings").dInt("draft_n") > 0,
          "\(label) changed token counts or omitted proposals.")
        if slots == 1, index == 0 {
          try check(reply.dPrefix().dInt("cached_tokens") == 0, "\(label) reused a cold prefix.")
        } else {
          try restored(reply, count: boundary, label: label)
        }
        return try reply.dChoice().dField("message")
      }
      if let baseline {
        try check(baseline == messages, "\(label) changed the serial continuations.")
      }
      baseline = messages
    }
  }

  private func active(slots: Int, paired: Bool) async throws -> [JSONValue] {
    let label = "active-\(slots)-\(paired)"
    var options: [String: JSONValue] = [
      "parallel": .int(slots), "active_kv_disk_mb": .int(1), "prefill_size": .int(Self.diskStep),
    ]
    if paired { options["draft_model"] = .string(Self.assistant) }
    return try await loaded(loadBody(Self.paired, options), label) { result in
      let memory = try result.dField("load_config").dField("memory_estimate")
      if paired { try check(memory.dInt("draft_cache_bytes") > 0, "Missing active draft cache.") }
      let shortLength = 300
      let longLength = 380
      let inputs = [
        String(repeating: "A", count: shortLength), String(repeating: "B", count: longLength),
      ]
      let bodies = inputs.map { prompt($0, model: Self.paired) }
      let replies = try await pair(bodies, parallel: slots > 1, label: label)
      return try replies.map { reply in
        let usage = try reply.dField("usage")
        let timing = try reply.dField("timings")
        let tile = 256
        try check(
          usage.dInt("prompt_tokens") > tile
            && usage.dInt("completion_tokens") == Self.ordinaryLength,
          "\(label) did not complete a two-tile request.")
        try check(
          timing.dInt("active_kv_read_bytes") > 0 && timing.dInt("active_kv_write_bytes") > 0,
          "Missing active attention reads or writes for \(label).")
        if paired { try check(timing.dInt("draft_n") > 0, "Missing active attention proposals.") }
        return try reply.dChoice().dField("message")
      }
    }
  }
}
