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
      let reply = try await request.body.consumeWithCancellationOnInboundClose { stream in
        let body = try await collectAudioUpload(stream)
        return try await AudioTranscription.handle(
          contentType: request.headers[.contentType], body: body
        ) { input in
          try await invokeSpeechHost(input)
        }
      }
      log.notice("speech.completed")
      return Response(
        status: .ok,
        headers: [.contentType: reply.contentType],
        body: .init(byteBuffer: ByteBuffer(data: reply.body)))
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
