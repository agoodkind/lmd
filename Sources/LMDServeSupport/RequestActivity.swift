//
//  RequestActivity.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore
import Synchronization

private let log = AppLogger.logger(category: "RequestActivity")

public final class RequestActivity: Sendable {
  public enum Outcome: String, Sendable {
    case completed
    case cancelled
    case timedOut
    case failed
  }

  public struct Counts: Encodable, Sendable {
    public internal(set) var submitted = 0
    public internal(set) var completed = 0
    public internal(set) var cancelled = 0
    public internal(set) var timedOut = 0
    public internal(set) var failed = 0
  }

  public struct Active: Encodable, Sendable {
    public let id: UUID
    public let model: String
    public let priority: String
    public internal(set) var phase: String
    public let maxNewTokens: Int?
    public internal(set) var ageMilliseconds: Double = 0
    public internal(set) var promptTokens: Int?
    public internal(set) var processedPromptTokens: Int?
    public internal(set) var cachedPromptTokens: Int?
    public internal(set) var cacheMode: String?
    public internal(set) var turboKVBits: ChatLoadOptions.TurboPrecision?
    public internal(set) var generatedTokens: Int?
  }

  public struct Snapshot: Encodable, Sendable {
    public let requests: Counts
    public let activeRequests: [Active]
    public let releasing: Bool
  }

  private struct State: Sendable {
    var requests = Counts()
    var active: [UUID: Entry] = [:]
    var releasing = false
  }

  private struct Entry: Sendable {
    let started: ContinuousClock.Instant
    var request: Active
  }

  private typealias Events = AsyncThrowingStream<BackendStreamEvent, Error>

  private static let gatewayTimeout = 504
  private static let firstErrorStatus = 400
  private static let millisecondsPerSecond: Double = 1_000
  private static let attosecondsPerMillisecond = 1e15
  private let state: Mutex<State>
  private let now: @Sendable () -> ContinuousClock.Instant

  public convenience init() {
    self.init { .now }
  }

  init(now: @escaping @Sendable () -> ContinuousClock.Instant) {
    self.now = now
    state = Mutex(State())
  }

  public func begin(id: UUID, model: String, priority: String, maxTokens: Int?) -> Bool {
    let request = Active(
      id: id, model: model, priority: priority, phase: "queued", maxNewTokens: maxTokens)
    return state.withLock { value in
      guard !value.releasing, value.active[id] == nil else { return false }
      value.active[id] = Entry(started: now(), request: request)
      value.requests.submitted += 1
      log.debug("request.submitted id=\(id.uuidString, privacy: .public)")
      return true
    }
  }

  public func update(id: UUID, phase: String, cache: CachePolicy? = nil) {
    state.withLock { value in
      guard value.active[id] != nil else { return }
      value.active[id]?.request.phase = phase
      if let cache {
        value.active[id]?.request.cacheMode = cache.mode
        value.active[id]?.request.turboKVBits = cache.turboKVBits
      }
      log.debug(
        "request.updated id=\(id.uuidString, privacy: .public) phase=\(phase, privacy: .public)"
      )
    }
  }

  public func end(id: UUID, outcome: Outcome) {
    state.withLock { value in
      guard value.active.removeValue(forKey: id) != nil else { return }
      switch outcome {
      case .completed: value.requests.completed += 1
      case .cancelled: value.requests.cancelled += 1
      case .timedOut: value.requests.timedOut += 1
      case .failed: value.requests.failed += 1
      }
      log.debug(
        "request.ended id=\(id.uuidString, privacy: .public) outcome=\(outcome.rawValue, privacy: .public)"
      )
    }
  }

  public func snapshot() -> Snapshot {
    state.withLock { value in
      let observedAt = now()
      let requests = value.active.values.map { entry in
        var request = entry.request
        let age = entry.started.duration(to: observedAt).components
        request.ageMilliseconds =
          Double(age.seconds) * Self.millisecondsPerSecond
          + Double(age.attoseconds) / Self.attosecondsPerMillisecond
        return request
      }
      return Snapshot(
        requests: value.requests,
        activeRequests: requests.sorted { $0.id.uuidString < $1.id.uuidString },
        releasing: value.releasing)
    }
  }

  public func beginRelease() -> Bool {
    state.withLock { value in
      guard value.active.isEmpty, !value.releasing else { return false }
      value.releasing = true
      log.info("release.started")
      return true
    }
  }

  public func endRelease() {
    state.withLock { value in
      value.releasing = false
      log.info("release.ended")
    }
  }

  public func observe(id: UUID, result: BackendChatResult) -> BackendChatResult {
    switch result {
    case .buffered(let status, _, _):
      end(id: id, outcome: Self.classify(status: status))
      return result
    case let .streaming(status, contentType, events, appendDoneFrame, lifetime):
      let eventStream = contentType.lowercased().hasPrefix("text/event-stream")
      state.withLock { value in
        // SwiftLM can send headers and a connection comment before the first forward pass.
        if eventStream, value.active[id]?.request.phase == "prefill" { return }
        value.active[id]?.request.phase = "streaming"
      }
      let observed = Events { sink in
        let task = Task {
          var progress = StreamProgress()
          do {
            for try await event in events {
              try Task.checkCancellation()
              if progress.read(event) {
                self.record(id: id, counts: progress.counts)
              }
              if case .terminated = sink.yield(event) { return }
            }
            try Task.checkCancellation()
            self.end(id: id, outcome: Self.classify(status: status))
            sink.finish()
          } catch {
            let outcome = Self.classify(status: status, error: error)
            if outcome == .failed {
              log.error("request.stream_failed id=\(id.uuidString, privacy: .public)")
            }
            self.end(id: id, outcome: outcome)
            sink.finish(throwing: error)
          }
        }
        sink.onTermination = { @Sendable termination in
          guard case .cancelled = termination else { return }
          self.end(id: id, outcome: .cancelled)
          task.cancel()
        }
      }
      return .streaming(
        statusCode: status,
        contentType: contentType,
        events: observed,
        appendDoneFrame: appendDoneFrame,
        lifetimeToken: lifetime)
    }
  }

  private func record(id: UUID, counts: TokenCounts) {
    let updated = state.withLock { value in
      guard value.active[id] != nil else { return false }
      value.active[id]?.request.phase = counts.hasOutput ? "streaming" : "prefill"
      value.active[id]?.request.promptTokens = counts.prompt
      value.active[id]?.request.processedPromptTokens = counts.processed
      value.active[id]?.request.cachedPromptTokens = counts.cached
      value.active[id]?.request.generatedTokens = counts.generated
      return true
    }
    if updated { log.debug("request.progress_updated id=\(id.uuidString, privacy: .public)") }
  }

  private static func classify(status: Int, error: Error? = nil) -> Outcome {
    let code = (error as? URLError)?.code
    if Task.isCancelled || error is CancellationError || code == .cancelled { return .cancelled }
    if status == gatewayTimeout || code == .timedOut { return .timedOut }
    if status >= firstErrorStatus || error != nil { return .failed }
    return .completed
  }

  /// The selected attention policy can apply to only some layers or prompt lengths.
  public struct CachePolicy: Sendable {
    let mode: String
    let turboKVBits: ChatLoadOptions.TurboPrecision?

    public init?(
      request: PreparedChatRequest,
      options: ChatLoadOptions?,
      contextLength: Int?,
      modelType: String? = nil
    ) {
      guard request.endpoint.generatesText, options?.cluster == nil else { return nil }
      let affine: ChatLoadOptions.AffineBits?
      if let value = request.json["kv_bits"], !(value is NSNull) {
        guard let bits = value as? Int, let precision = ChatLoadOptions.AffineBits(rawValue: bits)
        else { return nil }
        affine = precision
      } else {
        affine = options?.kvBits
      }
      if let affine {
        // Flint limits generation without turning full attention into a rotating cache.
        guard contextLength == nil || modelType == "flint",
          options?.activeKVDiskMB == nil, options?.kvFormat == nil,
          options?.usesCoreMLPrefill != true, options?.prefillBackend != .specPrefill,
          options?.usesDFlash != true
        else { return nil }
        mode = "affine\(affine.rawValue)"
      } else if let format = options?.kvFormat {
        mode = format.rawValue
      } else if options?.activeKVDiskMB != nil {
        mode = "active_disk"
      } else if options?.turboKV == true, contextLength == nil {
        // SwiftLM delays TurboQuant until the attention history exceeds its threshold.
        mode = "turboquant"
        turboKVBits = options?.turboKVBits ?? .three
        return
      } else {
        mode = "native"
      }
      turboKVBits = nil
    }
  }
}

// MARK: - TokenCounts

private struct TokenCounts: Equatable {
  var prompt: Int?
  var processed: Int?
  var cached: Int?
  var generated: Int?
  var emitted = false

  var hasOutput: Bool { emitted || (generated ?? 0) > 0 }

  mutating func record(_ frame: ProgressFrame) {
    if !hasOutput, frame.choices?.contains(where: \.hasOutput) == true { emitted = true }
    if let progress = frame.promptProgress,
      progress.cache >= 0, progress.cache <= progress.processed,
      progress.processed <= progress.total,
      progress.processed >= (processed ?? 0)
    {
      prompt = progress.total
      processed = progress.processed
      cached = progress.cache
    }
    if let generation = frame.generationProgress,
      generation.generated >= (generated ?? 0)
    {
      generated = generation.generated
    }
    let timing =
      frame.choices?.contains { $0.finishReason?.isEmpty == false } == true
      ? frame.timings : nil
    record(
      prompt: frame.usage?.promptTokens ?? timing?.promptN,
      generated: frame.usage?.completionTokens ?? timing?.predictedN)
    if let reportedCache = frame.usage?.promptTokensDetails?.cachedTokens ?? timing?.cacheN,
      let total = prompt, (0...total).contains(reportedCache)
    {
      cached = reportedCache
    }
  }

  mutating func record(prompt: Int?, generated: Int?) {
    if let prompt, prompt >= 0 {
      self.prompt = prompt
      processed = prompt
    }
    if let generated, generated >= 0 {
      self.generated = generated
    }
  }
}

// MARK: - ProgressFrame

private struct ProgressFrame: Decodable {
  struct Generation: Decodable {
    let generated: Int
  }

  struct ToolCall: Decodable {}

  struct Delta: Decodable {
    let content: String?
    let reasoningContent: String?
    let toolCalls: [ToolCall]?
  }

  struct Choice: Decodable {
    let delta: Delta?
    let text: String?
    let finishReason: String?

    var hasOutput: Bool {
      text?.isEmpty == false || delta?.content?.isEmpty == false
        || delta?.reasoningContent?.isEmpty == false || delta?.toolCalls?.isEmpty == false
    }
  }

  struct Usage: Decodable {
    struct Details: Decodable {
      let cachedTokens: Int?
    }

    let promptTokens: Int?
    let completionTokens: Int?
    let promptTokensDetails: Details?
  }

  struct Timings: Decodable {
    let promptN: Int?
    let predictedN: Int?
    let cacheN: Int?
  }

  let promptProgress: AnthropicMessages.Completion.PromptProgress?
  let generationProgress: Generation?
  let choices: [Choice]?
  let usage: Usage?
  let timings: Timings?
}

// MARK: - StreamProgress

private struct StreamProgress {
  private static let newline: UInt8 = 10
  private static let lineLimit = 1_048_576
  private static let prefix = Data("data:".utf8)
  private static let choices = Data(#""choices""#.utf8)
  private static let progressKeys = ["prompt_progress", "generation_progress", "usage", "timings"]
    .map { Data("\"\($0)\"".utf8) }

  private let decoder: JSONDecoder = {
    let configured = JSONDecoder()
    configured.keyDecodingStrategy = .convertFromSnakeCase
    return configured
  }()
  private var line = Data()
  private var skipLine = false
  private(set) var counts = TokenCounts()

  mutating func read(_ event: BackendStreamEvent) -> Bool {
    let before = counts
    switch event {
    case .finish(_, _, _, _, let usage?):
      counts.record(prompt: usage.promptTokens, generated: usage.completionTokens)
    case .content(_, _, _, let content) where !content.isEmpty:
      counts.emitted = true
    case .rawBytes(let bytes):
      var remaining = bytes
      while let end = remaining.firstIndex(of: Self.newline) {
        append(remaining[..<end])
        consumeLine()
        remaining = remaining[remaining.index(after: end)...]
      }
      append(remaining)
    default:
      break
    }
    return counts != before
  }

  private mutating func append(_ bytes: Data) {
    guard !skipLine else { return }
    guard bytes.count <= Self.lineLimit - line.count else {
      skipLine = true
      return
    }
    line.append(bytes)
  }

  // SwiftLM and the video host write each JSON payload on one SSE data line.
  private mutating func consumeLine() {
    defer {
      line.removeAll(keepingCapacity: true)
      skipLine = false
    }
    guard !skipLine, line.starts(with: Self.prefix),
      (!counts.hasOutput && line.contains(Self.choices))
        || Self.progressKeys.contains(where: { line.contains($0) })
    else { return }
    do {
      let frame = try decoder.decode(ProgressFrame.self, from: line.dropFirst(Self.prefix.count))
      counts.record(frame)
    } catch {
      log.error("request.invalid_progress")
    }
  }
}
