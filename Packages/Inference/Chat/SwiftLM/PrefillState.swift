//
//  PrefillState.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDServing
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "PrefillState")

// MARK: - PrefillState

// The generation executor and the HTTP stream share only this request's counters and sink.
final class PrefillState: @unchecked Sendable {
  private let lock = NSLock()
  private let report: Bool
  private var sink: AsyncStream<String>.Continuation?
  private var started = ContinuousClock.now
  private var model = ""
  private var text = false
  private var total = 0
  private var lookup = PromptReuse.miss
  private var replayed = false
  private var prefix = 0
  private var processed = 0
  private var generated = 0
  private var skipped = 0
  private var closed = false

  init(report: Bool = false) {
    self.report = report
  }

  var done: Bool { lock.withLock { closed } }
  var nPast: Int { lock.withLock { processed } }
  var skippedTokens: Int {
    get { lock.withLock { skipped } }
    set { lock.withLock { skipped = newValue } }
  }
  var replayedReply: Bool {
    get { lock.withLock { replayed } }
    set { lock.withLock { replayed = newValue } }
  }

  var reuse: PromptReuse {
    get { lock.withLock { lookup } }
    set { lock.withLock { lookup = newValue } }
  }

  func observe(_ parameters: inout GenerateParameters, legacy: Bool) {
    guard report || legacy else { return }
    parameters.prefill.prefix = { [weak self] count in
      guard let self else { return }
      lock.withLock { self.prefix = max(0, count) }
    }
    parameters.prefill.progress = { [weak self] count, _ in
      guard let self else { return }
      // MLX can enqueue a prefill chunk asynchronously.
      if report { Stream.defaultStream.synchronize() }
      lock.withLock { self.publish(self.prefix + count) }
    }
  }

  func begin(
    _ sink: AsyncStream<String>.Continuation, model: String, total: Int, text: Bool = false
  ) {
    lock.withLock {
      self.model = model
      self.text = text
      self.total = total
      self.started = .now
      if report { self.sink = sink }
    }
  }

  func update(nPast: Int) {
    lock.withLock { publish(nPast) }
  }

  func finish() {
    lock.withLock {
      publish(total)
      closed = true
      sink = nil
    }
  }

  func detach() {
    lock.withLock {
      closed = true
      sink = nil
    }
  }

  func reportGeneration(_ count: Int?, to output: AsyncStream<String>.Continuation) {
    guard report, let count else { return }
    lock.withLock {
      guard count > generated else { return }
      generated = count
      output.yield(
        "data: {\"choices\":[],\"generation_progress\":{\"generated\":\(count)}}\r\n\r\n")
    }
  }

  private struct Progress: Encodable {
    let total: Int
    let cache: Int
    let processed: Int
    let timeMs: Double
  }

  private struct Choice: Encodable {
    let index = 0
    let text: String?
    let delta: [String: String]?
  }

  private struct Chunk: Encodable {
    let id: String
    let object: String
    let model: String
    let created: Int
    let choices: [Choice]
    let promptProgress: Progress
  }

  private func publish(_ count: Int) {
    guard !closed else { return }
    let cached = lookup.cachedTokens
    let next = min(total, max(count, cached))
    guard next > processed else { return }
    processed = next
    guard let sink else { return }
    let progress = Progress(
      total: total,
      cache: cached,
      processed: next,
      timeMs: (ContinuousClock.now - started) / .milliseconds(1))
    let choice = Choice(text: text ? "" : nil, delta: text ? nil : [:])
    let chunk = Chunk(
      id: (text ? "cmpl-" : "chatcmpl-") + UUID().uuidString,
      object: text ? "text_completion" : "chat.completion.chunk",
      model: model,
      created: Int(Date().timeIntervalSince1970),
      choices: [choice],
      promptProgress: progress)
    do {
      let encoder = JSONEncoder()
      encoder.keyEncodingStrategy = .convertToSnakeCase
      let data = try encoder.encode(chunk)
      guard let message = String(data: data, encoding: .utf8) else {
        throw CocoaError(.fileReadInapplicableStringEncoding)
      }
      sink.yield("data: \(message)\r\n\r\n")
    } catch {
      log.error("prefill.encoding_failed error=\(error.localizedDescription, privacy: .private)")
      sink.yield(sseErrorChunk(error))
      closed = true
    }
  }

  func heartbeat(_ sink: AsyncStream<String>.Continuation) -> Task<Void, Never> {
    Task {
      let intervalSeconds = 2
      let period: DispatchTimeInterval = .seconds(intervalSeconds)
      let timer = DispatchSource.makeTimerSource()
      let (ticks, producer) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
      timer.setEventHandler { producer.yield(()) }
      timer.schedule(deadline: .now() + period, repeating: period)
      timer.activate()
      defer {
        timer.cancel()
        producer.finish()
      }
      for await _ in ticks {
        guard !done, !Task.isCancelled else { return }
        lock.withLock {
          guard !closed else { return }
          let elapsed = Int((ContinuousClock.now - started).components.seconds)
          sink.yield(
            ssePrefillChunk(nPast: processed, promptTokens: total, elapsedSeconds: elapsed))
        }
      }
    }
  }
}
