//
//  ClientStreamMonitor.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Hummingbird
import os

private let log = AppLogger.logger(category: "ClientStreamMonitor")

/// Keep the inbound request monitor active while a suspended producer cannot write to the socket.
public enum ClientStreamMonitor {
  public typealias Producer = Task<Void, Never>

  // Hummingbird can discard the response before it starts writing the body.
  private final class Lifetime: Sendable {
    let monitor: Producer

    init(_ monitor: Producer) { self.monitor = monitor }
    deinit { monitor.cancel() }
  }
  public typealias Deliver = @Sendable (Response) async -> Void

  @TaskLocal private static var current: OSAllocatedUnfairLock<Producer?>?

  public static func register(_ producer: Producer) {
    current?.withLock { $0 = producer }
  }

  @preconcurrency public static func response(
    _ run: @escaping @Sendable (@escaping Deliver) async throws -> Void
  ) async throws -> Response {
    let (replies, output) = AsyncThrowingStream<Response, Error>.makeStream()
    let producer = OSAllocatedUnfairLock<Producer?>(initialState: nil)
    let monitor = Task {
      do {
        try await $current.withValue(producer) {
          try await run { response in
            let task = producer.withLock { stored in
              defer { stored = nil }
              return stored
            }
            if case .terminated = output.yield(response) { task?.cancel() }
            output.finish()
            guard let task else { return }
            await withTaskCancellationHandler {
              await task.value
            } onCancel: {
              task.cancel()
            }
          }
        }
        output.finish()
      } catch {
        log.error("stream.producer_failed error=\(String(describing: error), privacy: .private)")
        producer.withLock { $0 }?.cancel()
        output.finish(throwing: error)
      }
    }
    return try await withTaskCancellationHandler {
      var iterator = replies.makeAsyncIterator()
      guard var response = try await iterator.next() else { throw CancellationError() }
      // Hummingbird resumes reading the connection when the body writer returns.
      // Wait for the monitor to release the only inbound iterator first.
      let body = response.body
      let lifetime = Lifetime(monitor)
      response.body = ResponseBody(contentLength: body.contentLength) { writer in
        defer { withExtendedLifetime(lifetime) { _ in () } }
        do {
          try await body.write(writer)
        } catch {
          monitor.cancel()
          await monitor.value
          throw error
        }
        await monitor.value
      }
      return response
    } onCancel: {
      monitor.cancel()
    }
  }
}
