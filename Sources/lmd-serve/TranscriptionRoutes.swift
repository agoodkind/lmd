//
//  TranscriptionRoutes.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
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
      return try await TranscriptionStream.response { send in
        try await request.body.consumeWithCancellationOnInboundClose { stream in
          let body = try await collectAudioUpload(stream)
          let upload = try AudioTranscription.parse(
            contentType: request.headers[.contentType], body: body)
          if upload.streaming {
            try await streamTranscription(upload.input, send: send)
            return nil
          }
          return try await AudioTranscription.handle(upload) { input in
            try await invokeSpeechHost(input)
          }
        }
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

private func streamTranscription(
  _ input: AudioTranscription.Input, send: @escaping TranscriptionStream.Send
) async throws {
  let final = try await withRealtimeHost { pipe in
    try await pipe.write(RealtimeSpeech.Command.upload(input), limit: RealtimeSpeech.uploadLimit)
    var transcript = RealtimeSpeech.Transcript(source: .upload)
    while let event = try await pipe.read(RealtimeSpeech.Event.self) {
      let fields = try transcript.receive(event)
      if transcript.finished { return fields }
      try await send(fields)
    }
    throw MediaRecognition.Failure.unavailable("The speech host closed unexpectedly.")
  }
  try await send(final)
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
