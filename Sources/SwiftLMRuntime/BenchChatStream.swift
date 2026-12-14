//
//  BenchChatStream.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "BenchChatStream")

public struct BenchChatResult: Sendable {
  public let response: Data
  public let metrics: BenchChatMetrics

  public init(response: Data, metrics: BenchChatMetrics) {
    self.response = response
    self.metrics = metrics
  }
}

// MARK: - DFlashMetrics

public struct DFlashMetrics: Codable, Sendable {
  public let proposedTokens: Int
  public let acceptedTokens: Int
  public let verifyCycles: Int
  public let verifyMs: Double
  public let draftMs: Double?
  public let replayMs: Double?
  public let elapsedMs: Double

  public var acceptanceRate: Double? {
    guard proposedTokens > 0 else { return nil }
    return Double(acceptedTokens) / Double(proposedTokens)
  }
}

// MARK: - BenchChatMetrics

public struct BenchChatMetrics: Codable, Sendable {
  public let engine: BrokerBenchBackend.ReferenceEngine?
  public let loadTimeSeconds: TimeInterval?
  public let loadConfig: [String: JSONValue]?
  public let requestedSampling: [String: JSONValue]?
  public let elapsedSeconds: TimeInterval
  public let firstTokenSeconds: TimeInterval?
  public let generationTokensPerSecond: Double?
  /// One stream event can contain several tokens during speculative decoding.
  public let outputGapSeconds: OutputGaps?

  public struct OutputGaps: Codable, Sendable {
    public let count: Int
    public let median: TimeInterval
    public let p95: TimeInterval
    public let maximum: TimeInterval

    init?(_ gaps: [TimeInterval]) {
      guard !gaps.isEmpty else { return nil }
      let values = gaps.sorted()
      count = values.count
      let divisor = 2
      let percentile = 0.95
      median = (values[(count - 1) / divisor] + values[count / divisor]) / Double(divisor)
      p95 = values[Int(ceil(Double(count) * percentile)) - 1]
      maximum = values[count - 1]
    }
  }

  public let promptTokens: Int
  public let completionTokens: Int
  public let cachedTokens: Int?
  public let dflash: DFlashMetrics?
  public let requestedIgnoreEos: BenchVariant.EndToken?

  public init(
    elapsedSeconds: TimeInterval,
    firstTokenSeconds: TimeInterval?,
    lastTokenSeconds: TimeInterval?,
    promptTokens: Int,
    completionTokens: Int,
    cachedTokens: Int?,
    dflash: DFlashMetrics? = nil,
    requestedIgnoreEos: BenchVariant.EndToken? = nil,
    outputGaps: [TimeInterval] = [],
    engine: BrokerBenchBackend.ReferenceEngine? = nil,
    loadTimeSeconds: TimeInterval? = nil,
    loadConfig: [String: JSONValue]? = nil,
    requestedSampling: [String: JSONValue]? = nil
  ) {
    self.engine = engine
    self.loadTimeSeconds = loadTimeSeconds
    self.loadConfig = loadConfig
    self.requestedSampling = requestedSampling
    outputGapSeconds = OutputGaps(outputGaps)
    self.elapsedSeconds = elapsedSeconds
    self.firstTokenSeconds = firstTokenSeconds
    self.promptTokens = promptTokens
    self.completionTokens = completionTokens
    self.cachedTokens = cachedTokens
    self.dflash = dflash
    self.requestedIgnoreEos = requestedIgnoreEos
    // The first token starts the interval. Ignore any delay before the usage event.
    if let firstTokenSeconds, let lastTokenSeconds, lastTokenSeconds > firstTokenSeconds,
      completionTokens > 1
    {
      generationTokensPerSecond =
        Double(completionTokens - 1) / (lastTokenSeconds - firstTokenSeconds)
    } else {
      generationTokensPerSecond = nil
    }
  }
}

// MARK: - BenchChatStream

/// The broker sends one JSON object per data line and ends each reply with [DONE].
struct BenchChatStream {
  struct Envelope: Codable {
    struct Message: Codable {
      let role: String?
      let content: String?
      let reasoningContent: String?
    }

    struct Choice: Codable {
      let index: Int?
      let delta: Message?
      let message: Message?
      let finishReason: String?
    }

    struct Usage: Codable {
      let promptTokens: Int
      let completionTokens: Int
      let completionTokensDetails: [String: JSONValue]?
      let totalTokens: Int?
      // A cache miss reports a null state_source. Older servers omit the key.
      let promptTokensDetails: [String: JSONValue]?
      let timings: [String: Double]?
      let dflash: DFlashMetrics?

      func cachedTokenCount() throws -> Int? {
        switch promptTokensDetails?["cached_tokens"] {
        case .int(let count): return count
        case nil, .null: return nil
        default: throw BrokerError.invalidStream("The cached_tokens count must be an integer.")
        }
      }
    }

    struct Failure: Codable {
      let message: String
    }

    let id: String?
    let model: String?
    let created: Int?
    let error: Failure?
    var object: String?
    var choices: [Choice]?
    var usage: Usage?
    var timings: [String: JSONValue]?
    var benchmark: BenchChatMetrics?
  }

  private typealias BrokerError = BrokerBenchBackend.BrokerError

  private let decoder: JSONDecoder = {
    let parser = JSONDecoder()
    parser.keyDecodingStrategy = .convertFromSnakeCase
    return parser
  }()
  private var envelope: Envelope?
  private var usage: Envelope.Usage?
  private var content = ""
  private var reasoning = ""
  private var finishReason: String?
  private var firstToken: TimeInterval?
  private var lastToken: TimeInterval?
  private var outputGaps: [TimeInterval] = []
  private let loadTimeSeconds: TimeInterval?
  private let loadConfig: [String: JSONValue]?
  private let requestedSampling: [String: JSONValue]?
  private let endToken: BenchVariant.EndToken?
  private let coldPromptCache: Bool
  private let reference: (engine: BrokerBenchBackend.ReferenceEngine, model: String)?

  init(
    endToken: BenchVariant.EndToken? = nil,
    coldPromptCache: Bool = false,
    reference: (engine: BrokerBenchBackend.ReferenceEngine, model: String)? = nil,
    loadTimeSeconds: TimeInterval? = nil,
    loadConfig: [String: JSONValue]? = nil,
    requestedSampling: [String: JSONValue]? = nil
  ) {
    self.loadTimeSeconds = loadTimeSeconds
    self.loadConfig = loadConfig
    self.requestedSampling = requestedSampling
    self.endToken = endToken
    self.coldPromptCache = coldPromptCache
    self.reference = reference
  }

  mutating func consume(_ line: String, elapsed: TimeInterval) throws -> BenchChatResult? {
    let prefix = "data:"
    guard line.hasPrefix(prefix) else { return nil }
    let payload = line.dropFirst(prefix.count).trimmingCharacters(in: .whitespaces)
    if payload == "[DONE]" {
      return try finish(elapsed: elapsed)
    }
    let chunk = try decoder.decode(Envelope.self, from: Data(payload.utf8))
    if let error = chunk.error {
      throw BrokerError.invalidStream(error.message)
    }
    if let reference, let model = chunk.model, model != reference.model {
      throw BrokerError.invalidStream("The server reported \(model) instead of \(reference.model).")
    }
    if let counts = chunk.usage {
      usage = counts
    }
    guard let choice = chunk.choices?.first else { return nil }
    if envelope == nil {
      if reference != nil, chunk.model == nil {
        throw BrokerError.invalidStream("The first chat choice omitted the model ID.")
      }
      envelope = chunk
    }
    if let reason = choice.finishReason {
      finishReason = reason
      envelope?.timings = chunk.timings
    }
    append(choice, elapsed: elapsed)
    return nil
  }

  private mutating func append(_ choice: Envelope.Choice, elapsed: TimeInterval) {
    guard let delta = choice.delta else { return }
    let text = delta.content ?? ""
    let thought = delta.reasoningContent ?? ""
    guard !text.isEmpty || !thought.isEmpty else { return }
    if firstToken == nil {
      firstToken = elapsed
      log.debug("bench.output_started elapsed_s=\(elapsed, privacy: .public)")
    }
    if let lastToken {
      outputGaps.append(elapsed - lastToken)
    }
    lastToken = elapsed
    content += text
    reasoning += thought
  }

  private func finish(elapsed: TimeInterval) throws -> BenchChatResult {
    guard var response = envelope, let finishReason else {
      throw BrokerError.invalidStream("The chat stream omitted the finish reason.")
    }
    guard let usage else {
      throw BrokerError.invalidStream("The chat stream omitted prompt or completion token counts.")
    }
    let cached = try usage.cachedTokenCount()
    if coldPromptCache, cached != 0 {
      throw BrokerError.invalidStream(
        "Cold trials require the server to report zero cached prompt tokens.")
    }
    let metrics = BenchChatMetrics(
      elapsedSeconds: elapsed,
      firstTokenSeconds: firstToken,
      lastTokenSeconds: lastToken,
      promptTokens: usage.promptTokens,
      completionTokens: usage.completionTokens,
      cachedTokens: cached,
      dflash: usage.dflash,
      requestedIgnoreEos: endToken,
      outputGaps: outputGaps,
      engine: reference?.engine,
      loadTimeSeconds: loadTimeSeconds,
      loadConfig: loadConfig,
      requestedSampling: requestedSampling
    )
    let message = Envelope.Message(
      role: "assistant", content: content, reasoningContent: reasoning.isEmpty ? nil : reasoning
    )
    response.object = "chat.completion"
    response.choices = [
      Envelope.Choice(index: 0, delta: nil, message: message, finishReason: finishReason)
    ]
    response.usage = usage
    response.benchmark = metrics
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    return BenchChatResult(response: try encoder.encode(response), metrics: metrics)
  }
}
