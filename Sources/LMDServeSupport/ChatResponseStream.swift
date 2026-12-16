//
//  ChatResponseStream.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import AsyncAlgorithms
import Hummingbird

private let log = AppLogger.logger(category: "ChatResponseStream")
private let signposter = AppLogger.signposter(category: "Performance")

public enum ChatResponseStream {
  typealias Send = @Sendable (BackendChatResult) async throws -> Void

  // Read events in the task that Hummingbird cancels on disconnect, even between writes.
  @preconcurrency public static func response(
    for body: RequestBody,
    route: @escaping @Sendable (RequestBody) async throws -> BackendChatResult
  ) async throws -> Response {
    try await response { send in
      try await body.consumeWithCancellationOnInboundClose { source in
        try await send(route(source))
      }
    }
  }

  static func response(
    _ produce: @escaping @Sendable (@escaping Send) async throws -> Void
  ) async throws -> Response {
    let results = AsyncThrowingChannel<BackendChatResult, Error>()
    let frames = AsyncThrowingChannel<ByteBuffer, Error>()
    let producer = Task {
      let interval = signposter.beginInterval("chat.stream")
      defer { signposter.endInterval("chat.stream", interval) }
      do {
        try await produce { result in
          await results.send(result)
          try await forward(result, to: frames)
        }
        results.finish()
        frames.finish()
      } catch {
        log.notice("chat.interrupted kind=\(String(reflecting: type(of: error)), privacy: .public)")
        results.fail(error)
        frames.fail(error)
      }
    }

    return try await withTaskCancellationHandler {
      var iterator = results.makeAsyncIterator()
      guard let result = try await iterator.next() else { throw CancellationError() }
      var response = renderBackendChatResult(result)
      guard case .streaming(_, _, _, _, let upstream) = result else {
        await producer.value
        return response
      }
      response.body = streaming(frames, producer: producer, upstream: upstream)
      return response
    } onCancel: {
      producer.cancel()
    }
  }

  private static func forward(
    _ result: BackendChatResult, to frames: AsyncThrowingChannel<ByteBuffer, Error>
  ) async throws {
    guard case let .streaming(_, _, events, appendDone, lifetime) = result else {
      return
    }
    let body = BackendStreamingBodySequence(
      events: events, appendDoneFrame: appendDone, lifetimeToken: lifetime)
    for try await buffer in body {
      try Task.checkCancellation()
      await frames.send(buffer)
    }
    try Task.checkCancellation()
  }

  private static func streaming(
    _ frames: AsyncThrowingChannel<ByteBuffer, Error>,
    producer: Task<Void, Never>,
    upstream: BackendLifetimeToken?
  ) -> ResponseBody {
    // A failed header write can discard the body before Hummingbird calls its writer.
    let lifetime = BackendLifetimeToken {
      producer.cancel()
      await producer.value
      await upstream?.finish()
    }
    return ResponseBody { writer in
      do {
        try await writer.write(frames)
        try Task.checkCancellation()
        try await writer.finish(nil)
      } catch {
        await lifetime.finish()
        throw error
      }
      await lifetime.finish()
    }
  }
}
