//
//  InferenceLifecycleChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import Synchronization

private let log = AppLogger.logger(category: "InferenceLifecycleChecks")

enum InferenceLifecycleChecks {
  private static let model = "lmd-fixtures/Qwen35-Video-Smoke"
  private static let videoDeadline: TimeInterval = 120
  private static let longDeadline: TimeInterval = 1_800
  private static let statusDeadline: TimeInterval = 10
  private static let unloadDeadline: TimeInterval = 30
  private static let samplesPerSecond = 2
  private static let completionTokens = 4
  private static let projectedBytes: Int64 = 4_294_967_296
  private static let reserveBytes: Int64 = 21_474_836_480

  static func runSmoke(context: InferenceContext, broker: InferenceBroker) async throws {
    try checkPort(context)
    try context.require(context.endpoint.port == Int(broker.port), "The smoke broker port differs.")
    log.info("inference.smoke_started port=\(broker.port, privacy: .public)")
    var checks = InferenceChecks()
    for target in ["smoke", "video-smoke"] {
      try await checks.attempt(target) {
        try smokeCommand(target, context: context, broker: broker)
      }
    }
    try await checks.attempt("video-reply") {
      try await smokeReply(context)
    }
    try await checks.attempt("video-unload") {
      try await unloadVideo(context, label: "video-smoke")
    }
    try await checks.attempt("memory-telemetry") {
      try verifyTelemetry(context, broker: broker)
    }
    try checks.requireSuccess()
    log.notice("inference.lifecycle_verified port=\(broker.port, privacy: .public)")
  }

  private static func checkPort(_ context: InferenceContext) throws {
    let minimumPort = 1_024
    let productionPort = 5_400
    guard let port = context.endpoint.port, port >= minimumPort, port != productionPort,
      context.endpoint.host == "localhost"
    else { throw InferenceFailure("Use the isolated broker's loopback port for lifecycle checks.") }
  }

  private static func verifyTelemetry(_ context: InferenceContext, broker: InferenceBroker) throws {
    log.debug("inference.telemetry_check_started label=\(broker.label, privacy: .public)")
    let telemetry = broker.work.appending(path: "data/memory.jsonl")
    let data = try Data(contentsOf: telemetry)
    guard let last = data.split(separator: UInt8(ascii: "\n")).last,
      try !JSONDecoder().decode([String: JSONValue].self, from: Data(last)).isEmpty
    else { throw InferenceFailure("The broker did not record memory telemetry.") }
    try data.write(to: context.evidence.appending(path: "memory.jsonl"), options: .atomic)
  }

  private static func smokeCommand(
    _ target: String, context: InferenceContext, broker: InferenceBroker
  ) throws {
    log.debug("inference.smoke_command_started target=\(target, privacy: .public)")
    let environment = [
      "SWIFT_MK_BIN": broker.root.appending(path: ".make/swift-mk").path,
      "LMD_PORT": String(broker.port),
      "LMD_HOST": "localhost",
      "LMD_BINARY_DIR": broker.products.path,
      "LMD_SMOKE_USE_RUNNING_DAEMON": "1",
      "LMD_VIDEO_MODEL": model,
      "LMD_VIDEO_SAMPLE_FILE": context.fixtures.appending(path: "video/red.mp4").path,
      "LMD_VIDEO_MAX_TOKENS": String(completionTokens),
      "LMD_VIDEO_TIMEOUT_SECONDS": String(Int(videoDeadline)),
    ]
    _ = try InferenceProcess.run(
      URL(fileURLWithPath: "/usr/bin/env"),
      ["swift", "Tools/lmd-dev.swift", target, broker.products.lastPathComponent],
      directory: broker.root,
      environment: environment,
      output: context.evidence.appending(path: "\(target).log"))
  }

  private static func smokeReply(_ context: InferenceContext) async throws {
    let client = InferenceDraftSuites(context: context, catalog: [])
    let expected = try client.read("video", "expected")
    let request = try client.read("video", "video-request")
    let reply = try await fetch(
      context, route: "/v1/chat/completions", label: "video", timeout: videoDeadline, body: request)
    let choice = try reply.dChoice()
    let usage = try reply.dField("usage")
    try client.check(
      choice.dString("finish_reason") == expected.dString("finish_reason")
        && reply.dContent() == expected.dString("generated_text")
        && usage.dInt("prompt_tokens") == expected.dInt("prompt_tokens")
        && usage.dInt("completion_tokens") == expected.dInt("completion_tokens"),
      "The video smoke reply differs from the exported reference.")
  }

  private static func snapshot(_ context: InferenceContext, _ stage: String) async throws
    -> [JSONValue]
  {
    let result = try await fetch(
      context, route: "/swiftlmd/loaded", label: "\(stage)-loaded", timeout: statusDeadline)
    return try result.dList("models")
  }

  static func longVideo(_ context: InferenceContext) async throws {
    try checkPort(context)
    var checks = InferenceChecks()
    try await checks.attempt("long-video-replies") {
      try await longVideoReplies(context)
    }
    try await checks.attempt("long-video-unload") {
      try await unloadVideo(context, label: "long-video")
      let remaining = try await snapshot(context, "unloaded")
      try context.require(remaining.isEmpty, "The video model remained resident after unload.")
    }
    try checks.requireSuccess()
  }

  private static func longVideoReplies(_ context: InferenceContext) async throws {
    let catalog = try await fetch(
      context, route: "/v1/models", label: "long-video-catalog", timeout: statusDeadline)
    let client = InferenceDraftSuites(context: context, catalog: try catalog.dList("data"))
    guard let entry = try client.catalog.first(where: { try $0.dString("id") == model }) else {
      throw InferenceFailure("The broker did not discover \(model).")
    }
    let inputs = try entry.dField("capabilities")
    try client.check(
      entry.dString("kind") == "chat" && inputs.dField("text") == .bool(true)
        && inputs.dField("vision") == .bool(true) && inputs.dField("video") == .bool(true)
        && inputs.dInt("video_sampling_fps") == samplesPerSecond,
      "The broker advertised incorrect Qwen3.5 video capabilities.")
    let initial = try await snapshot(context, "cold")
    try client.check(initial.isEmpty, "The long-video check requires a cold broker.")
    let frames = 32
    let prompt = 85
    let controlFrames = 2
    let controlTokens = 70
    try await complete(client, stage: "cold", frames: frames, prompt: prompt)
    let loaded = try await snapshot(context, "resident")
    let resident = try loaded.contains { modelEntry in
      let fields = try modelEntry.dMap()
      return try modelEntry.dString("kind") == "chat"
        && modelEntry.dField("capabilities").dField("video") == .bool(true)
        && (fields["model_id"] == .string(model) || fields["catalog_id"] == .string(model))
    }
    try client.check(resident, "The cold request did not leave the video model resident.")
    try await complete(client, stage: "warm", frames: frames, prompt: prompt)
    try await complete(client, stage: "control", frames: controlFrames, prompt: controlTokens)
    _ = try await snapshot(context, "done")
  }

  private static func unloadVideo(_ context: InferenceContext, label: String) async throws {
    let loaded = try await snapshot(context, "\(label)-cleanup")
    let resident = try loaded.contains { entry in
      let fields = try entry.dMap()
      return fields["catalog_id"] == .string(model) || fields["model_id"] == .string(model)
    }
    guard resident else { return }
    _ = try await fetch(
      context,
      route: "/api/v1/models/unload",
      label: "\(label)-unload",
      timeout: unloadDeadline,
      body: .object(["model": .string(model)]))
  }

  private static func complete(
    _ client: InferenceDraftSuites, stage: String, frames: Int, prompt: Int
  ) async throws {
    let available = try InferenceProcess.checkMemory()
    try client.check(
      available - projectedBytes >= reserveBytes,
      "Long-video inference requires a 4 GiB allocation above the 20 GiB reserve.")
    let request = try client.read(
      "long-video", stage == "control" ? "control-request" : "long-request")
    let reply = try await fetch(
      client.context,
      route: "/v1/chat/completions",
      label: "long-video-\(stage)",
      timeout: longDeadline,
      body: request)
    let choice = try reply.dChoice()
    try client.check(
      reply.dString("object") == "chat.completion" && reply.dString("model") == model
        && choice.dField("message").dString("role") == "assistant"
        && reply.dContent() == "AAAA" && choice.dString("finish_reason") == "length",
      "Unexpected \(stage) long-video reply.")
    let usage = try reply.dField("usage")
    let timings = try reply.dField("timings")
    try client.check(
      usage.dInt("prompt_tokens") == prompt && usage.dInt("completion_tokens") == completionTokens
        && usage.dInt("total_tokens") == prompt + completionTokens
        && timings.dInt("prompt_n") == prompt && timings.dInt("predicted_n") == completionTokens,
      "Unexpected \(stage) long-video counts.")
    let metadata = try reply.dField("metadata")
    try client.check(
      metadata.dInt("video_count") == 1 && metadata.dInt("sampled_frame_count") == frames
        && metadata.dInt("requested_max_frames") == frames
        && metadata.dInt("sampled_fps") == samplesPerSecond
        && metadata.dInt("requested_fps") == samplesPerSecond,
      "Unexpected \(stage) long-video sampling.")
    for key in ["prompt_ms", "predicted_ms"] {
      switch try timings.dField(key) {
      case .double(let value) where value >= 0: continue
      case .int(let value) where value >= 0: continue
      default: throw InferenceFailure("Expected nonnegative \(stage) timing \(key).")
      }
    }
  }

  private static func fetch(
    _ context: InferenceContext,
    route: String,
    label: String,
    timeout: TimeInterval,
    body: JSONValue? = nil
  ) async throws -> JSONValue {
    _ = try InferenceProcess.checkMemory()
    log.debug("inference.video_request label=\(label, privacy: .public)")
    let configuration = InferenceContext.sessionConfiguration(timeout: timeout)
    let metrics = VideoMetrics()
    let session = URLSession(configuration: configuration, delegate: metrics, delegateQueue: nil)
    defer { session.invalidateAndCancel() }
    let url = try context.url(for: route)
    var request = URLRequest(url: url, timeoutInterval: timeout)
    if let body {
      request.httpMethod = "POST"
      request.setValue("application/json", forHTTPHeaderField: "Content-Type")
      let bytes = try JSONEncoder().encode(body)
      request.httpBody = bytes
      try bytes.write(
        to: context.evidence.appending(path: "\(label)-request.json"), options: .atomic)
    }
    let (data, response) = try await session.data(for: request)
    try data.write(to: context.evidence.appending(path: "\(label)-response"), options: .atomic)
    guard let http = response as? HTTPURLResponse else {
      throw InferenceFailure("Expected an HTTP response for \(label).")
    }
    try metrics.save(http, directory: context.evidence, label: label)
    let success = 200
    try context.require(http.statusCode == success, "\(label) returned HTTP \(http.statusCode).")
    return try JSONDecoder().decode(JSONValue.self, from: data)
  }
}

// MARK: - VideoMetrics

private final class VideoMetrics: InferenceHTTPDelegate, @unchecked Sendable {
  struct Sample: Sendable {
    let connect: TimeInterval
    let startTransfer: TimeInterval
    let total: TimeInterval
  }

  private let captured = Mutex<Sample?>(nil)

  func urlSession(
    _: URLSession,
    task _: URLSessionTask,
    didFinishCollecting metrics: URLSessionTaskMetrics
  ) {
    let start = metrics.taskInterval.start
    guard let transaction = metrics.transactionMetrics.last,
      let firstByte = transaction.responseStartDate
    else { return }
    let sample = Sample(
      connect: transaction.connectEndDate?.timeIntervalSince(start) ?? 0,
      startTransfer: firstByte.timeIntervalSince(start),
      total: metrics.taskInterval.duration)
    captured.withLock { $0 = sample }
  }

  func save(_ http: HTTPURLResponse, directory: URL, label: String) throws {
    log.debug("inference.saving_video_metrics label=\(label, privacy: .public)")
    let fields = http.allHeaderFields.reduce(into: [String: String]()) { result, field in
      result[String(describing: field.key)] = String(describing: field.value)
    }
    let encoder = JSONEncoder()
    let response = try encoder.encode(fields)
    try response.write(to: directory.appending(path: "\(label)-headers.json"), options: .atomic)
    guard let sample = captured.withLock({ $0 }) else {
      throw InferenceFailure("URLSession did not record timings for \(label).")
    }
    let timing = "\(http.statusCode) \(sample.connect) \(sample.startTransfer) \(sample.total)\n"
    try Data(timing.utf8).write(
      to: directory.appending(path: "\(label)-times.txt"), options: .atomic)
  }
}
