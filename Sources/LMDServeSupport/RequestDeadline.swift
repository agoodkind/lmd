//
//  RequestDeadline.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMRuntime

private let log = AppLogger.logger(category: "RequestDeadline")

/// The same deadline covers admission, the first response header and the stream.
public struct RequestDeadline: Sendable {
  public let instant: ContinuousClock.Instant
  private let now: @Sendable () -> ContinuousClock.Instant
  private let wait: @Sendable (ContinuousClock.Instant) async throws -> Void

  public init(instant: ContinuousClock.Instant) {
    self.init(instant: instant) { instant in
      let remaining = ContinuousClock.now.duration(to: instant)
      guard remaining > .zero else { return }
      let timer = DispatchSource.makeTimerSource(queue: .global())
      let (events, sink) = AsyncStream<Void>.makeStream()
      let nanosecondsPerSecond: Int64 = 1_000_000_000
      let duration = remaining.components
      let delay =
        duration.seconds * nanosecondsPerSecond + duration.attoseconds / nanosecondsPerSecond
      timer.schedule(deadline: .now() + .nanoseconds(Int(clamping: delay)))
      timer.setEventHandler { sink.finish() }
      timer.resume()
      defer { timer.cancel() }
      var iterator = events.makeAsyncIterator()
      _ = await iterator.next()
    }
  }

  init(
    instant: ContinuousClock.Instant,
    now: @escaping @Sendable () -> ContinuousClock.Instant = { .now },
    wait: @escaping @Sendable (ContinuousClock.Instant) async throws -> Void
  ) {
    self.instant = instant
    self.now = now
    self.wait = wait
  }

  private func checkActive() throws {
    try Task.checkCancellation()
    guard now() < instant else { throw URLError(.timedOut) }
  }

  @preconcurrency public func run<Value: Sendable>(
    _ operation: @escaping @Sendable () async throws -> Value
  )
    async throws -> Value
  {
    try checkActive()
    let (answers, sink) = AsyncThrowingStream<Value, Error>.makeStream()
    let timer = watchdog(sink)
    let worker = Task {
      do {
        try checkActive()
        let response = try await operation()
        try checkActive()
        sink.yield(response)
        sink.finish()
      } catch {
        if !Task.isCancelled { log.error("request.operation_failed") }
        sink.finish(throwing: error)
      }
    }
    defer {
      worker.cancel()
      timer.cancel()
    }
    var iterator = answers.makeAsyncIterator()
    guard let response = try await iterator.next() else { throw CancellationError() }
    return response
  }

  private func watchdog<Value: Sendable>(_ sink: AsyncThrowingStream<Value, Error>.Continuation)
    -> Task<Void, Never>
  {
    Task {
      do {
        try await wait(instant)
        try Task.checkCancellation()
        log.debug("request.deadline_expired")
        sink.finish(throwing: URLError(.timedOut))
      } catch {
        if !Task.isCancelled {
          log.error("request.timer_failed")
          sink.finish(throwing: error)
        }
      }
    }
  }

  func observeStream(_ result: BackendChatResult) -> BackendChatResult {
    guard case let .streaming(status, type, source, done, lifetime) = result else { return result }
    let events = AsyncThrowingStream<BackendStreamEvent, Error> { sink in
      let timer = watchdog(sink)
      let relay = Task {
        do {
          for try await event in source {
            try checkActive()
            if case .terminated = sink.yield(event) { return }
          }
          try checkActive()
          sink.finish()
        } catch {
          if !Task.isCancelled { log.error("request.stream_stopped") }
          sink.finish(throwing: error)
        }
      }
      sink.onTermination = { @Sendable _ in
        timer.cancel()
        relay.cancel()
      }
    }
    return .streaming(
      statusCode: status,
      contentType: type,
      events: events,
      appendDoneFrame: done,
      lifetimeToken: lifetime)
  }
}

// MARK: - RequestPolicy

public struct RequestPolicy: Sendable {
  private static let badRequest = 400
  private static let busy = 503
  private static let gatewayTimeout = 504
  let priority: RequestPriority
  let deadline: RequestDeadline?
  let maxTokens: Int?

  public enum Invalid: Error {
    case priority
    case timeout
  }

  public init(_ ingress: ParsedChatIngress, receivedAt: ContinuousClock.Instant) throws {
    let keys = ["priority", "timeout", "max_completion_tokens", "max_tokens"]
    let input = ingress.json.filter { keys.contains($0.key) }.mapValues(JSONValue.from)
    try self.init(input, receivedAt: receivedAt)
  }

  init(_ fields: [String: JSONValue], receivedAt: ContinuousClock.Instant) throws {
    if let value = fields["priority"], value != .null {
      guard case .string(let name) = value, let selection = RequestPriority(rawValue: name) else {
        throw Invalid.priority
      }
      priority = selection
    } else {
      priority = .normal
    }
    if let value = fields["timeout"], value != .null {
      let seconds: Double
      switch value {
      case .int(let count): seconds = Double(count)
      case .double(let count): seconds = count
      default: throw Invalid.timeout
      }
      guard seconds.isFinite, seconds > 0, seconds <= Double(Int32.max)
      else { throw Invalid.timeout }
      deadline = RequestDeadline(instant: receivedAt.advanced(by: .seconds(seconds)))
    } else {
      deadline = nil
    }
    if case .int(let limit) = fields["max_completion_tokens"] ?? fields["max_tokens"] {
      maxTokens = limit
    } else {
      maxTokens = nil
    }
  }

  public static func rejection(_ error: Invalid) -> BackendChatResult {
    let message: String =
      switch error {
      case .priority: "Set priority to foreground, normal or background."
      case .timeout: "Set timeout to a positive number of seconds within the supported range."
      }
    return backendErrorResult(
      statusCode: badRequest, message: message, type: "invalid_request_error")
  }

  @preconcurrency public func serve(
    id: UUID,
    model: String,
    activity: RequestActivity,
    operation: @escaping @Sendable () async throws -> BackendChatResult
  ) async throws -> BackendChatResult {
    log.debug(
      "request.admission id=\(id, privacy: .public) priority=\(priority.rawValue, privacy: .public)"
    )
    guard activity.begin(id: id, model: model, priority: priority.rawValue, maxTokens: maxTokens)
    else {
      return backendErrorResult(
        statusCode: Self.busy, message: "The broker is releasing weights.", type: "engine_busy")
    }
    do {
      let result = try await RequestPriority.$current.withValue(priority) {
        guard let deadline else { return try await operation() }
        return try await deadline.observeStream(deadline.run(operation))
      }
      return activity.observe(id: id, result: result)
    } catch let error as URLError where error.code == .timedOut {
      activity.end(id: id, outcome: .timedOut)
      return backendErrorResult(
        statusCode: Self.gatewayTimeout,
        message: "The request exceeded its deadline.",
        type: "request_timeout")
    } catch {
      let cancelled =
        Task.isCancelled || error is CancellationError
        || (error as? URLError)?.code == .cancelled
      activity.end(id: id, outcome: cancelled ? .cancelled : .failed)
      throw error
    }
  }
}
