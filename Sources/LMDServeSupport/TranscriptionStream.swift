//
//  TranscriptionStream.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import AsyncAlgorithms
import Foundation
import Hummingbird

private let log = AppLogger.logger(category: "TranscriptionStream")
private let signposter = AppLogger.signposter(category: "Performance")

public enum TranscriptionStream {
  public typealias Send = @Sendable ([String: String]) async throws -> Void
  private enum Output: Sendable {
    case buffered(AudioTranscription.Reply)
    case event(ByteBuffer)
  }

  // The producer owns the inbound disconnect watcher until the last segment or cancellation.
  @preconcurrency public static func response(
    _ produce: @escaping @Sendable (@escaping Send) async throws -> AudioTranscription.Reply?
  ) async throws -> Response {
    let frames = AsyncThrowingChannel<Output, Error>()
    let producer = Task {
      let interval = signposter.beginInterval("transcription.produce")
      defer { signposter.endInterval("transcription.produce", interval) }
      do {
        let reply = try await produce { fields in
          let data = try encodeSSEData(fields)
          await frames.send(.event(ByteBuffer(data: data)))
          try Task.checkCancellation()
        }
        if let reply { await frames.send(.buffered(reply)) }
        try Task.checkCancellation()
        frames.finish()
        log.notice("speech.completed")
      } catch {
        log.notice(
          "speech.interrupted kind=\(String(reflecting: type(of: error)), privacy: .public)")
        frames.fail(error)
      }
    }
    let lifetime = BackendLifetimeToken {
      producer.cancel()
      await producer.value
    }
    return try await withTaskCancellationHandler {
      var iterator = frames.makeAsyncIterator()
      guard let first = try await iterator.next() else { throw CancellationError() }
      switch first {
      case .buffered(let reply):
        await producer.value
        return Response(
          status: .ok,
          headers: [.contentType: reply.contentType],
          body: .init(byteBuffer: ByteBuffer(data: reply.body)))
      case .event(let first):
        return streaming(first, frames: frames, lifetime: lifetime)
      }
    } onCancel: {
      producer.cancel()
    }
  }

  private static func streaming(
    _ first: ByteBuffer,
    frames: AsyncThrowingChannel<Output, Error>,
    lifetime: BackendLifetimeToken
  ) -> Response {
    let body = ResponseBody { writer in
      do {
        try await writer.write(first)
        var iterator = frames.makeAsyncIterator()
        while let part = try await next(&iterator) {
          guard case .event(let frame) = part else {
            throw MediaRecognition.Failure.unavailable("Unexpected buffered response.")
          }
          try await writer.write(frame)
        }
        try Task.checkCancellation()
        try await writer.finish(nil)
      } catch {
        await lifetime.finish()
        throw error
      }
      await lifetime.finish()
    }
    return Response(
      status: .ok,
      headers: [.contentType: "text/event-stream", .cacheControl: "no-cache"],
      body: body)
  }

  private static func next(
    _ iterator: inout AsyncThrowingChannel<Output, Error>.Iterator
  ) async throws -> Output? {
    do {
      return try await iterator.next()
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.error("speech.stream_failed")
      let fields = ["type": "error", "detail": "Apple Speech could not finish transcription."]
      return .event(ByteBuffer(data: try encodeSSEData(fields)))
    }
  }
}
