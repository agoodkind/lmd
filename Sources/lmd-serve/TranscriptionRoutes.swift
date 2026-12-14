//
//  TranscriptionRoutes.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import AsyncAlgorithms
import Foundation
import Hummingbird
import LMDServeSupport

private let log = AppLogger.logger(category: "TranscriptionRoutes")
private let signposter = AppLogger.signposter(category: "Performance")

func registerTranscriptionRoutes(on router: Router<BasicRequestContext>) {
  registerSpeechRoutes(on: router)
  router.post("/v1/audio/transcriptions") { request, _ async throws -> Response in
    let interval = signposter.beginInterval("speech.transcribe", id: signposter.makeSignpostID())
    defer { signposter.endInterval("speech.transcribe", interval) }
    do {
      return try await request.body.consumeWithCancellationOnInboundClose { stream in
        let body = try await collectAudioUpload(stream)
        let upload = try AudioTranscription.parse(
          contentType: request.headers[.contentType], body: body)
        if upload.streaming { return try await streamTranscription(upload.input) }
        let reply = try await AudioTranscription.handle(upload) { input in
          try await invokeSpeechHost(input)
        }
        log.notice("speech.completed")
        return Response(
          status: .ok,
          headers: [.contentType: reply.contentType],
          body: .init(byteBuffer: ByteBuffer(data: reply.body)))
      }
    } catch let failure as AudioTranscription.Failure {
      return transcriptionFailure(failure)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.error("speech.failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
      return errorResponse(
        status: .internalServerError,
        message: "The transcription request failed.",
        type: "transcription_error")
    }
  }
}

private func streamTranscription(_ input: AudioTranscription.Input) async throws -> Response {
  let frames = AsyncThrowingChannel<ByteBuffer, Error>()
  let producer = Task {
    do {
      let final = try await withRealtimeHost { pipe in
        try await pipe.write(
          RealtimeSpeech.Command.upload(input), limit: RealtimeSpeech.uploadLimit)
        var transcript = RealtimeSpeech.Transcript(source: .upload)
        while let event = try await pipe.read(RealtimeSpeech.Event.self) {
          let fields = try transcript.receive(event)
          let frame = ByteBuffer(data: try encodeSSEData(fields))
          if transcript.finished { return frame }
          await frames.send(frame)
          try Task.checkCancellation()
        }
        throw MediaRecognition.Failure.unavailable("The speech host closed unexpectedly.")
      }
      await frames.send(final)
      frames.finish()
      log.notice("speech.stream_finished")
    } catch {
      log.notice(
        "speech.stream_interrupted kind=\(String(reflecting: type(of: error)), privacy: .public)")
      frames.fail(error)
    }
  }
  let lifetime = BackendLifetimeToken {
    producer.cancel()
    await producer.value
  }

  // Wait for the first result before committing the HTTP status on a malformed recording.
  var iterator = frames.makeAsyncIterator()
  guard let first = try await iterator.next() else { throw CancellationError() }
  let body = ResponseBody { writer in
    defer { producer.cancel() }
    try await writer.write(first)
    for try await frame in frames {
      try await writer.write(frame)
    }
    try await writer.finish(nil)
    await lifetime.finish()
  }
  return Response(
    status: .ok, headers: [.contentType: "text/event-stream", .cacheControl: "no-cache"], body: body
  )
}

private func collectAudioUpload(_ stream: RequestBody) async throws -> Data {
  var data = Data()
  for try await chunk in stream {
    guard chunk.readableBytes <= AudioTranscription.bodyLimit - data.count else {
      throw AudioTranscription.Failure.tooLarge
    }
    data.append(contentsOf: chunk.readableBytesView)
  }
  return data
}

private func transcriptionFailure(_ failure: AudioTranscription.Failure) -> Response {
  switch failure {
  case .invalid(let message):
    return errorResponse(status: .badRequest, message: message, type: "invalid_request_error")
  case .tooLarge:
    return errorResponse(
      status: .contentTooLarge,
      message: "Upload an audio file of 25 MiB or less.",
      type: "invalid_request_error")
  case .unavailable(let message):
    return errorResponse(
      status: .serviceUnavailable,
      message: message,
      type: "transcription_unavailable")
  }
}
