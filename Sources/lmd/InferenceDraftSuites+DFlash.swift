//
//  InferenceDraftSuites+DFlash.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceDraftDFlash")

extension InferenceDraftSuites {
  func drafts() async throws {
    log.info("draft.families_started")
    var checks = InferenceChecks()
    try await checks.attempt("explicit-drafts") { try await explicitCases() }
    try await checks.attempt("qwen4") {
      try await checkpoint(
        "qwen4", model: Self.qwen4, modes: ["resident", "auto-dflash2", "streamed-dflash2"])
    }
    try await checks.attempt("qwen38") {
      try await checkpoint(
        "qwen38", model: "fixture/Qwen3.8-27B-reduced", modes: ["resident", "explicit-dflash2"])
    }
    try await checks.attempt("streamed-candidate-trees") { try await streamedTrees() }
    try await checks.attempt("streamed-restarts") { try await streamedRestarts() }
    try await checks.attempt("standard-drafts") { try await standard() }
    try checks.finish(at: context.evidence.appending(component: "draft-checks.json"))
  }

  private func rejected(_ body: JSONValue, _ label: String, message: String) async throws {
    let result = try await context.request(
      Self.load, label: "\(label)-automatic", body: body, status: Self.invalidStatus)
    let failure = try result.dField("error")
    try check(
      failure.dString("message").contains(message),
      "Unexpected automatic selection error for \(label).")
    if label == "qwen38" {
      try check(
        failure.dString("type") == "invalid_request", "Qwen3.8 returned the wrong error type.")
    }
  }

  private struct ExplicitCase {
    let folder: String
    let model: String
    let prompt: Int
    let completion: Int
    let diagnostic: String
  }

  private func explicitCases() async throws {
    let generic = "Select a compatible DFlash2 draft with --draft-model."
    let inklingPrompt = 7
    let moePrompt = 6
    let flashPrompt = 5
    let standardCompletion = 12
    let moeCompletion = 14
    let ornithCompletion = 9
    let cases = [
      ExplicitCase(
        folder: "inkling-draft",
        model: "fixture/inkling-target",
        prompt: inklingPrompt,
        completion: standardCompletion,
        diagnostic: "Choose an explicit compatible Inkling DFlash2 draft."),
      ExplicitCase(
        folder: "qwen36",
        model: "fixture/qwen36-moe-target",
        prompt: moePrompt,
        completion: moeCompletion,
        diagnostic: generic),
      ExplicitCase(
        folder: "flash-next",
        model: "fixture/flash-next-target",
        prompt: flashPrompt,
        completion: standardCompletion,
        diagnostic: "Select the released Flash-Next text checkpoint for DFlash2."),
      ExplicitCase(
        folder: "ornith",
        model: "fixture/ornith-target",
        prompt: moePrompt,
        completion: ornithCompletion,
        diagnostic: generic),
    ]
    var checks = InferenceChecks()
    for item in cases {
      try await checks.attempt(item.folder) { try await verifyExplicit(item) }
    }
    try await checks.attempt("flint") {
      let expected = try read("flint", "chat-expected")
      let item = ExplicitCase(
        folder: "flint",
        model: "fixture/flint-target",
        prompt: try expected.dInt("prompt_tokens"),
        completion: try expected.dInt("completion_tokens"),
        diagnostic: "Select a compatible Flint DFlash2 draft with --draft-model.")
      try await verifyExplicit(item, reference: expected)
    }
    try checks.finish(at: context.evidence.appending(component: "explicit-draft-checks.json"))
  }

  private func verifyExplicit(_ item: ExplicitCase, reference: JSONValue? = nil) async throws {
    try discover(item.model)
    let automatic = try explicitLoad(item, mode: "automatic")
    try await rejected(automatic, item.folder, message: item.diagnostic)
    if item.folder == "ornith" {
      let positive = try await selected(item, mode: "positive")
      let negative = try await selected(item, mode: "negative")
      try check(
        !positive.text.isEmpty && positive.text == negative.text
          && positive.accepted > 0 && negative.accepted == 0,
        "Ornith sidecar parity or acceptance failed.")
    } else {
      let result = try await selected(item, mode: "explicit")
      if let reference {
        try check(
          result.text == reference.dString("content") && result.accepted > 0,
          "Flint did not reproduce the reference and accept a draft.")
      }
    }
  }

  private func explicitLoad(_ item: ExplicitCase, mode: String) throws -> JSONValue {
    if item.folder != "qwen36" {
      return try read(item.folder, "\(mode)-load-request", model: item.model)
    }
    var options: [String: JSONValue] = [
      "speculation": .string("dflash2"), "language_only": .bool(true),
    ]
    if mode == "explicit" { options["draft_model"] = .string("fixture/qwen36-moe-dflash2") }
    var body = try loadBody(item.model, options).dMap()
    let contextLength = 32
    body["context_length"] = .int(contextLength)
    return .object(body)
  }

  private func selected(_ item: ExplicitCase, mode: String) async throws -> (
    text: String, accepted: Int
  ) {
    let body = try explicitLoad(item, mode: mode)
    let label = "\(item.folder)-\(mode)"
    return try await loaded(body, label) { result in
      let config = try result.dField("load_config")
      let requested = try body.dField("chat").dString("draft_model")
      let actual = try config.dField("chat").dString("draft_model")
      try check(
        URL(fileURLWithPath: requested).lastPathComponent
          == URL(fileURLWithPath: actual).lastPathComponent,
        "\(label) selected the wrong checkpoint.")
      try check(
        config.dField("memory_estimate").dInt("draft_bytes") > 0,
        "\(label) omitted the draft reservation.")
      let response = try await chat(read(item.folder, "chat-request", model: item.model), label)
      let times = try response.dField("timings")
      let proposals = try times.dInt("draft_n")
      let accepted = try times.dInt("draft_n_accepted")
      try check(
        response.dChoice().dString("finish_reason") == "length"
          && times.dInt("prompt_n") == item.prompt
          && times.dInt("predicted_n") == item.completion,
        "Unexpected completion for \(label).")
      try check(
        proposals > 0 && accepted >= 0 && accepted <= proposals, "Invalid \(label) draft counts.")
      return (try response.dContent(), accepted)
    }
  }

  private func checkpoint(_ folder: String, model: String, modes: [String]) async throws {
    try discover(model)
    let expected = try read(folder, "expected")
    let request = try read(folder, "chat-request")
    let unload = try read(folder, "unload")
    if folder == "qwen38" {
      try await rejected(read(folder, "load-auto-dflash2"), folder, message: "--draft-model")
    }
    for mode in modes {
      let label = "\(folder)-\(mode)"
      var body = try read(folder, mode == "streamed-dflash2" ? "load-auto-dflash2" : "load-\(mode)")
      if mode == "streamed-dflash2" {
        body = try body.dOptions(["stream_experts": .bool(true)])
        try await streamedEstimate(body)
      }
      try await loaded(body, label, unload: unload) { result in
        if mode != "resident" {
          let options = try result.dField("load_config").dField("chat")
          try check(
            options.dString("speculation") == "dflash2"
              && options.dString("draft_model").hasSuffix("/" + expected.dString("draft")),
            "Incorrect \(label) draft.")
        }
        let reply = try await chat(request, label)
        let usage = try reply.dField("usage")
        try check(
          reply.dChoice().dString("finish_reason") == "length"
            && usage.dInt("prompt_tokens") == expected.dInt("prompt_tokens")
            && usage.dInt("completion_tokens") == expected.dList("tokens").count
            && reply.dContent() == expected.dString("content"),
          "\(label) differed from exported reference.")
        if mode == "resident" {
          try check(usage.dMap()["dflash"] == nil, "Resident \(label) used a draft.")
          return
        }
        let stats = try usage.dField("dflash")
        let proposed = try stats.dInt("proposed_tokens")
        try check(proposed > 0, "\(label) did not propose tokens.")
        if folder == "qwen38" {
          let minimumCycles = 2
          try check(
            proposed > stats.dInt("accepted_tokens") && stats.dInt("verify_cycles") > minimumCycles,
            "Qwen3.8 did not reject a proposal across multiple cycles.")
        }
      }
    }
  }

  private func streamedEstimate(_ body: JSONValue) async throws {
    var request = try body.dMap()
    request["estimate_only"] = .bool(true)
    let memory = try await estimated(.object(request), label: "qwen4-streamed-estimate")
    let storage = try memory.dField("expert_streaming")
    try check(
      memory.dInt("draft_bytes") > 0 && memory.dInt("draft_cache_bytes") > 0,
      "Missing streamed draft memory.")
    for key in ["streamed_bytes", "cache_limit_bytes", "workspace_bytes"] {
      try check(storage.dInt(key) > 0, "Missing Qwen4 \(key).")
    }
  }

  private func streamedTrees() async throws {
    let expected = try read("qwen4", "expected")
    let draft = try read("qwen4/" + expected.dString("draft"), "config")
    let width = try draft.dInt("block_size")
    try check(
      draft.dField("dflash_config").dInt("selector_top_k") > 1 && width > 1,
      "Missing selector alternatives.")
    let load = try read("qwen4", "load-auto-dflash2").dOptions([
      "parallel": .int(Self.concurrentSlots), "stream_experts": .bool(true),
    ])
    let request = try read("qwen4", "chat-request")
    try await loaded(load, "streamed-tree") { result in
      let memory = try result.dField("load_config").dField("memory_estimate")
      try check(
        memory.dInt("parallel") == Self.concurrentSlots
          && memory.dField("expert_streaming").dInt("streamed_bytes") > 0,
        "Qwen4 did not reserve two slots with streamed weights.")
      for reply in try await pair([request, request], parallel: true, label: "streamed-tree") {
        try check(
          reply.dContent() == expected.dString("content"),
          "Candidate verification changed the resident reply.")
        let stats = try reply.dField("usage").dField("dflash")
        let cycles = try stats.dInt("verify_cycles")
        let nodes = try stats.dInt("candidate_nodes")
        let maximumNodes = 16
        let branches = 2
        try check(
          cycles > 0 && nodes == stats.dInt("proposed_tokens")
            && stats.dInt("accepted_tokens") < nodes,
          "Missing candidate proposals or rejection.")
        try check(
          nodes > (width - 1) * cycles
            && nodes <= min(maximumNodes, branches * (width - 1)) * cycles,
          "Qwen4 candidate count fell outside the branching budget.")
      }
    }
  }

  private func streamedRestarts() async throws {
    var checks = InferenceChecks()
    for (format, snapshot) in [
      ("bf16", "exact"), ("int8", "exact"), ("nvfp4", "exact"), ("int8", "int8"),
    ] {
      let label = "streamed-\(format)-\(snapshot)"
      try await checks.attempt(label) {
        try await streamedRestart(format: format, snapshot: snapshot, label: label)
      }
    }
    try checks.finish(at: context.evidence.appending(component: "streamed-restart-checks.json"))
  }

  private func streamedRestart(format: String, snapshot: String, label: String) async throws {
    let body = try read("qwen4", "load-auto-dflash2").dOptions([
      "stream_experts": .bool(true), "kv_format": .string(format),
      "state_format": .string("bf16"),
      "recurrent_snapshot": .string(snapshot), "prompt_cache_disk_mb": .int(Self.diskQuota),
    ])
    let request = try read("qwen4", "chat-request")
    let replies = try await restart(body, chat: request, label: label) { [self] config in
      let storage = try config.dField("memory_estimate").dField("expert_streaming")
      try check(
        storage.dInt("streamed_bytes") > 0
          && config.dField("chat").dString("speculation") == "dflash2",
        "Missing \(label) expert reservation or draft.")
    }
    for reply in replies {
      let usage = try reply.dField("usage")
      try check(
        usage.dInt("completion_tokens") == request.dInt("max_tokens")
          && usage.dField("dflash").dInt("proposed_tokens") > 0,
        "Incomplete \(label) generation."
      )
    }
    let prefix = 2
    try restored(replies[1], count: prefix, label: label)
    let cold = try replies[0].dContent().unicodeScalars
    let warm = try replies[1].dContent().unicodeScalars
    let changed = zip(cold, warm).count { $0 != $1 } + abs(cold.count - warm.count)
    let difference = RestartDifference(
      attention: format,
      snapshot: snapshot,
      changedCharacters: changed,
      coldCharacters: cold.count,
      warmCharacters: warm.count)
    try JSONEncoder().encode(difference).write(
      to: context.evidence.appending(path: "\(label)-difference.json"), options: .atomic)
    try check(snapshot != "exact" || changed == 0, "\(label) changed \(changed) characters.")
    log.notice(
      "draft.restart_differences label=\(label, privacy: .public) count=\(changed, privacy: .public)"
    )
  }

  private struct RestartDifference: Encodable {
    let attention: String
    let snapshot: String
    let changedCharacters: Int
    let coldCharacters: Int
    let warmCharacters: Int
  }
}
