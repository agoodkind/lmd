//
//  ChatUsage.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ChatUsage")

public struct ChatUsage: Sendable, Equatable {
  public let input: Int64?
  public let completion: Int64?
  public let cached: Int64?

  private typealias Events = AsyncThrowingStream<BackendStreamEvent, Error>

  private static let success = 200..<300

  private struct Envelope: Decodable {
    let usage: Counts?
  }

  // Decode timings separately. Older hosts can send partial timings beside valid usage.
  private struct FinishFrame: Decodable {
    struct Choice: Decodable {
      let finishReason: String?
    }

    struct Timings: Decodable {
      let promptN: Int64
      let predictedN: Int64
      let cacheN: Int64
    }

    let choices: [Choice]
    let timings: Timings
  }

  private struct Counts: Decodable {
    let promptTokens: Int64?
    let completionTokens: Int64?
    let promptTokensDetails: Details?

    struct Details: Decodable {
      let cachedTokens: Int64?
    }
  }

  private init?(input: Int64?, completion: Int64?, cached: Int64?) {
    let values = [input, completion, cached].compactMap(\.self)
    guard !values.isEmpty, values.allSatisfy({ $0 >= 0 }) else { return nil }
    if let input, let cached, cached > input { return nil }
    self.input = input
    self.completion = completion
    self.cached = cached
  }

  private static func decode(_ body: Data) -> ChatUsage? {
    do {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      guard let usage = try decoder.decode(Envelope.self, from: body).usage else { return nil }
      return ChatUsage(
        input: usage.promptTokens,
        completion: usage.completionTokens,
        cached: usage.promptTokensDetails?.cachedTokens
      )
    } catch {
      log.debug("usage.invalid_payload")
      return nil
    }
  }

  private static func finishUsage(_ data: Data) -> ChatUsage? {
    do {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let frame = try decoder.decode(FinishFrame.self, from: data)
      guard let reason = frame.choices.first?.finishReason, !reason.isEmpty else { return nil }
      let counts = frame.timings
      // SwiftLM includes cached tokens in prompt_n.
      return ChatUsage(input: counts.promptN, completion: counts.predictedN, cached: counts.cacheN)
    } catch {
      log.debug("usage.invalid_timings")
      return nil
    }
  }

  @preconcurrency public static func observe(
    _ result: BackendChatResult, record: @escaping @Sendable (ChatUsage) async -> Void
  ) async -> BackendChatResult {
    switch result {
    case let .buffered(status, _, body):
      if success.contains(status), let sample = decode(body) { await record(sample) }
      return result
    case let .streaming(status, contentType, events, appendDoneFrame, lifetime):
      guard success.contains(status) else { return result }
      let observed = Events { sink in
        let task = Task {
          var stream = StreamUsage()
          do {
            for try await event in events {
              try Task.checkCancellation()
              stream.read(event)
              if case .terminated = sink.yield(event) { return }
            }
            try Task.checkCancellation()
            if let sample = stream.finalUsage() { await record(sample) }
            sink.finish()
          } catch {
            if !Task.isCancelled { log.error("usage.stream_failed") }
            sink.finish(throwing: error)
          }
        }
        sink.onTermination = { @Sendable _ in task.cancel() }
      }
      return .streaming(
        statusCode: status,
        contentType: contentType,
        events: observed,
        appendDoneFrame: appendDoneFrame,
        lifetimeToken: lifetime
      )
    }
  }

  // SSE chunks can split a JSON line anywhere, including inside a UTF-8 character.
  private struct StreamUsage {
    private static let newline: UInt8 = 10
    private static let lineLimit = 1_048_576
    private var line = Data()
    private var skipLine = false
    private var sample: ChatUsage?
    private var finishSample: ChatUsage?

    mutating func read(_ event: BackendStreamEvent) {
      switch event {
      case .finish(_, _, _, _, let usage?):
        sample = ChatUsage(
          input: Int64(usage.promptTokens),
          completion: Int64(usage.completionTokens),
          cached: nil
        )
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
    }

    private mutating func append(_ bytes: Data) {
      guard !skipLine else { return }
      guard bytes.count <= Self.lineLimit - line.count else {
        skipLine = true
        return
      }
      line.append(bytes)
    }

    private mutating func consumeLine() {
      defer {
        line.removeAll(keepingCapacity: true)
        skipLine = false
      }
      let prefix = "data:".utf8
      guard !skipLine, line.starts(with: prefix) else { return }
      let data = line.dropFirst(prefix.count)
      if data.contains(Data(#""usage""#.utf8)), let value = ChatUsage.decode(data) {
        sample = value
      } else if sample == nil, data.contains(Data(#""timings""#.utf8)),
        let value = ChatUsage.finishUsage(data)
      {
        finishSample = value
      }
    }

    mutating func finalUsage() -> ChatUsage? {
      consumeLine()
      return sample ?? finishSample
    }
  }
}
