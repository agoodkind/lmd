//
//  InferenceArchitectureChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceArchitectureChecks")

enum InferenceArchitectureChecks {
  private static let chatRoute = "/v1/chat/completions"
  private static let expectedCompletion = 2
  private static let shortClip = 2
  private static let frameRate = 8
  private static let mixedVideoTokens = 11

  private enum Checkpoint: String, CaseIterable {
    case deepSeek = "fixture/deepseek-v41-vision"
    case inkling = "fixture/inkling-reduced"
    case kimi = "kimi-review/k3"
    case kimi31 = "kimi-review/k31"
    case omni = "fixture/qwen3-omni"
    case packed = "fixture/inkling-nvfp4-reduced"

    var inputs: Set<String> {
      switch self {
      case .kimi, .kimi31: ["text"]
      case .deepSeek: ["text", "vision"]
      case .inkling, .packed: ["text", "vision", "audio"]
      case .omni: ["text", "vision", "audio", "video"]
      }
    }

    var label: String { rawValue.replacingOccurrences(of: "/", with: "-") }
  }

  static func run(context: InferenceContext) async throws {
    let catalog = try await context.request("/v1/models", label: "architecture-catalog")
    let client = InferenceDraftSuites(context: context, catalog: try catalog.dList("data"))
    var checks = InferenceChecks()
    for checkpoint in Checkpoint.allCases {
      try await checks.attempt(checkpoint.rawValue) {
        try await verify(checkpoint, client)
      }
    }
    try checks.finish(at: context.evidence.appending(component: "architecture-checks.json"))
  }

  private static func verify(_ checkpoint: Checkpoint, _ client: InferenceDraftSuites) async throws
  {
    let model = checkpoint.rawValue
    let label = checkpoint.label
    guard let entry = try client.catalog.first(where: { try $0.dString("id") == model }) else {
      throw InferenceFailure("The broker did not discover \(model).")
    }
    try client.check(entry.dString("kind") == "chat", "Expected chat support for \(model).")
    let inputs = try entry.dField("capabilities")
    for kind in ["text", "vision", "audio", "video"] {
      try client.check(
        inputs.dField(kind) == .bool(checkpoint.inputs.contains(kind)),
        "Unexpected \(kind) capability for \(model).")
    }
    if checkpoint == .omni {
      let incomplete = try client.catalog.contains { try $0.dString("id") == model + "-incomplete" }
      try client.check(!incomplete, "The catalog advertised an incomplete Qwen3 Omni checkpoint.")
    }
    let body = client.loadBody(model, ["parallel": .int(1)])
    try await client.loaded(body, label) { result in
      let memory = try result.dField("load_config").dField("memory_estimate")
      try client.check(memory.dInt("parallel") == 1, "Expected one slot for \(model).")
      switch checkpoint {
      case .kimi, .kimi31: try await kimi(checkpoint, client)
      case .deepSeek: try await deepSeek(checkpoint, client)
      case .inkling, .packed: try await inkling(checkpoint, client)
      case .omni: try await omni(checkpoint, client)
      }
      let loaded = try await client.context.request("/swiftlmd/loaded", label: "\(label)-loaded")
      let models = try loaded.dList("models")
      let isResident = try models.contains { try $0.dMap()["catalog_id"] == .string(model) }
      try client.check(isResident, "The broker did not report \(model) as loaded.")
    }
    if checkpoint == .omni { try await video(client) }
    log.notice("architecture.verified model=\(model, privacy: .public)")
  }

  private static func kimi(_ checkpoint: Checkpoint, _ client: InferenceDraftSuites) async throws {
    let name = checkpoint == .kimi ? "reference-k3" : "reference"
    let expected = try client.read("kimi", name)
    var request = try expected.dField("request").dMap()
    request["model"] = .string(checkpoint.rawValue)
    let reply = try await client.chat(.object(request), checkpoint.label)
    try client.check(
      reply.dContent() == expected.dString("expected_text"),
      "\(checkpoint.label) changed the reference continuation.")
    try usage(reply, prompt: expected.dList("prompt_ids").count, completion: 1, label: name)
  }

  private static func deepSeek(_ checkpoint: Checkpoint, _ client: InferenceDraftSuites)
    async throws
  {
    let textCount = 8
    let imageCount = 20
    let counts = ["text": textCount, "image": imageCount]
    for (kind, count) in counts.sorted(by: { $0.value < $1.value }) {
      let label = "\(checkpoint.label)-\(kind)"
      var request = try client.read("v41", "\(kind)-request", model: checkpoint.rawValue).dMap()
      if ProcessInfo.processInfo.environment["LMD_PHASE1_PROBE_V41_STREAM"] == "1" {
        var stream = request
        stream["stream"] = .bool(true)
        stream["stream_options"] = .object(["include_usage": .bool(true)])
        _ = try await client.context.exchange(
          chatRoute, label: "\(label)-stream", body: .object(stream))
      }
      request["ignore_eos"] = .bool(true)
      let reply = try await client.chat(.object(request), label)
      _ = try reply.dChoice()
      try usage(reply, prompt: count, completion: expectedCompletion, label: label)
    }
  }

  private static func inkling(_ checkpoint: Checkpoint, _ client: InferenceDraftSuites) async throws
  {
    let folder = checkpoint == .packed ? "inkling-packed" : "inkling"
    let imageCount = 4
    let audioCount = 3
    let mixedCount = 6
    let counts = ["text": 1, "image": imageCount, "audio": audioCount, "mixed": mixedCount]
    for (kind, count) in counts.sorted(by: { $0.key < $1.key }) {
      let label = "\(checkpoint.label)-\(kind)"
      var request = try client.read(folder, kind, model: checkpoint.rawValue).dMap()
      request["ignore_eos"] = .bool(true)
      let reply = try await client.chat(.object(request), label)
      try usage(reply, prompt: count, completion: expectedCompletion, label: label)
    }
  }

  private static func usage(_ reply: JSONValue, prompt: Int, completion: Int, label: String) throws
  {
    let counts = try reply.dField("usage")
    guard try counts.dInt("prompt_tokens") == prompt,
      try counts.dInt("completion_tokens") == completion
    else { throw InferenceFailure("Unexpected prompt or completion count for \(label).") }
  }

  private static func omni(_ checkpoint: Checkpoint, _ client: InferenceDraftSuites) async throws {
    let reference = try client.read("qwen3-omni", "expected-prompt-usage")
    let audio = try reference.dInt("text") + reference.dInt("mixed") - reference.dInt("image")
    let kinds = Set(try reference.dMap().keys).union(["audio"])
    for kind in kinds.sorted() {
      let label = "\(checkpoint.label)-\(kind)"
      let name = kind == "audio" ? "mixed" : kind
      let source = try client.read("qwen3-omni", "\(name)-request", model: checkpoint.rawValue)
      var request = try source.dMap()
      if kind == "audio" {
        let messages = try source.dList("messages")
        request["messages"] = .array(
          try messages.map { message in
            var item = try message.dMap()
            let content = try message.dList("content").filter { part in
              try part.dString("type") != "image_url"
            }
            item["content"] = .array(content)
            return .object(item)
          })
      }
      request["ignore_eos"] = .bool(true)
      let reply = try await client.chat(.object(request), label)
      let count = try kind == "audio" ? audio : reference.dInt(kind)
      try usage(reply, prompt: count, completion: expectedCompletion, label: label)
      try client.check(reply.dList("choices").count == 1, "Expected one choice for \(label).")
    }
  }

  private static func video(_ client: InferenceDraftSuites) async throws {
    let model = Checkpoint.omni.rawValue
    let clip = client.context.fixtures.appending(path: "red_32x32_2s.mp4")
    guard FileManager.default.isReadableFile(atPath: clip.path) else {
      throw InferenceFailure("Provide the Qwen3 Omni video fixture at \(clip.path).")
    }
    func unload() async throws {
      _ = try await client.context.request(
        "/api/v1/models/unload",
        label: "omni-video-unload",
        body: .object(["model": .string(model)]))
    }
    do {
      let longClip = 4
      let shortTokens = 8
      let longTokens = 12
      for (frames, expected) in [(shortClip, shortTokens), (longClip, longTokens)] {
        let label = "omni-video-\(frames)"
        let videoURL: JSONValue = .object([
          "url": .string(clip.absoluteString), "fps": .int(frameRate), "max_frames": .int(frames),
        ])
        let parts: [JSONValue] = [
          .object(["type": .string("video_url"), "video_url": videoURL]),
          .object(["type": .string("text"), "text": .string("ab")]),
        ]
        let reply = try await client.chat(videoPrompt(parts), label)
        try usage(reply, prompt: expected, completion: 1, label: label)
        try client.check(reply.dList("choices").count == 1, "Expected one choice for \(label).")
        if frames == shortClip { try await mixedVideo(client, parts: parts) }
      }
    } catch {
      let failure = error
      do { try await unload() } catch {
        let message =
          "\(failure.localizedDescription) Omni video unload failed. \(error.localizedDescription)"
        if failure is InferenceRunInterruption { throw InferenceRunInterruption(message) }
        throw InferenceFailure(message)
      }
      throw failure
    }
    do {
      try await unload()
    } catch {
      throw InferenceFailure("Omni video unload failed. \(error.localizedDescription)")
    }
  }

  private static func videoPrompt(_ parts: [JSONValue]) -> JSONValue {
    .object([
      "model": .string(Checkpoint.omni.rawValue), "max_tokens": .int(1), "temperature": .int(0),
      "messages": .array([.object(["role": .string("user"), "content": .array(parts)])]),
    ])
  }

  private static func mixedVideo(_ client: InferenceDraftSuites, parts: [JSONValue]) async throws {
    let mixed = try client.read("qwen3-omni", "mixed-request")
    guard let content = try mixed.dList("messages").first?.dList("content"),
      let audio = try content.first(where: { try $0.dString("type") == "input_audio" }),
      let image = try content.first(where: { try $0.dString("type") == "image_url" })
    else { throw InferenceFailure("Provide both image and audio in the Omni mixed fixture.") }
    let reply = try await client.chat(videoPrompt([audio] + parts), "omni-video-wav")
    try usage(reply, prompt: mixedVideoTokens, completion: 1, label: "omni-video-wav")
    let rejected = try await client.context.request(
      chatRoute,
      label: "omni-video-image",
      body: videoPrompt([image] + parts),
      status: InferenceDraftSuites.invalidStatus)
    try client.check(
      rejected.dField("error").dString("message").contains("still images"),
      "The broker did not explain why it rejected video with still images.")
  }
}
