//
//  InferenceVisionChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceVisionChecks")

struct InferenceVisionChecks: Sendable {
  let context: InferenceContext

  private static let model = "fixture/qwen3-vl-batch"
  private static let generationLength = 5
  private static let compressionStart = 8_192
  private static let longPrompt = 8_200
  private static let shortPrompt = 12
  private static let affineLow = 4
  private static let affineHigh = 8
  private static let turboBits = 3.5
  private static let concurrentSlots = 2
  private static let promptEntries = 4
  private static let diskMiB = 32
  private static let loadStatus = 202

  func run() async throws {
    let paths = ["qwen3-vl/image.png", "omni/image.png"]
    let images = try paths.map { try Data(contentsOf: context.fixtures.appendingPathComponent($0)) }
    try context.require(
      Set(images).count == paths.count, "Supply two distinct compressed vision images.")
    let modes: [(String, [String: JSONValue])] = [
      ("bf16", ["kv_format": .string("bf16")]), ("int8", ["kv_format": .string("int8")]),
      ("affine4", ["kv_bits": .int(Self.affineLow)]),
      ("affine8", ["kv_bits": .int(Self.affineHigh)]),
      ("turbo", ["turbo_kv_bits": .double(Self.turboBits)]),
    ]
    for (mode, options) in modes {
      let count = mode == "turbo" ? Self.longPrompt : Self.shortPrompt
      let prompts = images.map { Self.prompt(image: $0, length: count) }
      let serial = try await replies(mode, options: options, prompts: prompts, slots: 1)
      let parallel = try await replies(
        mode, options: options, prompts: prompts, slots: Self.concurrentSlots)
      try context.require(
        serial == parallel, "Compressed vision \(mode) changed the serial replies.")
      log.info("inference.vision_verified mode=\(mode, privacy: .public)")
    }
  }

  private static func prompt(image: Data, length: Int) -> JSONValue {
    let uri = "data:image/png;base64,\(image.base64EncodedString())"
    let media: JSONValue = .object([
      "type": .string("image_url"), "image_url": .object(["url": .string(uri)]),
    ])
    let text: JSONValue = .object([
      "type": .string("text"), "text": .string(String(repeating: "A", count: length)),
    ])
    return .object([
      "model": .string(model), "temperature": .int(0), "max_tokens": .int(generationLength),
      "ignore_eos": .bool(true),
      "messages": .array([
        .object(["role": .string("user"), "content": .array([media, text])])
      ]),
    ])
  }

  private func replies(
    _ mode: String, options: [String: JSONValue], prompts: [JSONValue], slots: Int
  ) async throws -> [JSONValue] {
    let label = "batch-vision-\(mode)-\(slots)"
    let cache: [String: JSONValue] = [
      "parallel": .int(slots),
      "prompt_cache_entries": .int(Self.promptEntries),
      "prompt_cache_disk_mb": .int(Self.diskMiB),
    ]
    let body: JSONValue = .object([
      "model": .string(Self.model), "echo_load_config": .bool(true),
      "chat": .object(options.merging(cache) { _, selected in selected }),
    ])
    let loaded = try await context.request(
      "/api/v1/models/load", label: "\(label)-load", body: body, status: Self.loadStatus)
    let estimate = try loaded.dField("load_config").dField("memory_estimate")
    let reservedSlots = try estimate.dInt("parallel")
    try context.require(reservedSlots == slots, "Unexpected slot reservation for \(label).")
    let messages = try await complete(prompts, mode: mode, label: label, slots: slots)
    _ = try await context.request(
      "/api/v1/models/unload",
      label: "\(label)-unload",
      body: .object(["model": .string(Self.model)]))
    return messages
  }

  private func complete(_ prompts: [JSONValue], mode: String, label: String, slots: Int)
    async throws
    -> [JSONValue]
  {
    if slots == 1 {
      var replies: [JSONValue] = []
      for (index, prompt) in prompts.enumerated() {
        try await replies.append(
          message(prompt, mode: mode, label: "\(label)-\(index)", warm: false))
      }
      return replies
    }
    return try await withThrowingTaskGroup(of: (Int, JSONValue).self) { group in
      for (index, prompt) in prompts.enumerated() {
        group.addTask {
          try await (index, message(prompt, mode: mode, label: "\(label)-\(index)", warm: true))
        }
      }
      var messages: [(Int, JSONValue)] = []
      for try await message in group { messages.append(message) }
      return messages.sorted { $0.0 < $1.0 }.map(\.1)
    }
  }

  private func message(_ prompt: JSONValue, mode: String, label: String, warm: Bool) async throws
    -> JSONValue
  {
    let reply = try await context.request("/v1/chat/completions", label: label, body: prompt)
    let usage = try reply.dField("usage")
    let output = try usage.dInt("completion_tokens")
    let tokens = try usage.dInt("prompt_tokens")
    let cached = try usage.dField("prompt_tokens_details").dInt("cached_tokens")
    try context.require(
      output == Self.generationLength, "Short compressed vision reply for \(label).")
    try context.require(
      mode != "turbo" || tokens > Self.compressionStart,
      "The image request did not cross the compression threshold.")
    try context.require(
      cached == (warm ? tokens - 1 : 0), "Unexpected image prefix reuse for \(label).")
    return try reply.dChoice().dField("message")
  }
}
