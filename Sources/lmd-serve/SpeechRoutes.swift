//
//  SpeechRoutes.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import AppLogger
import Foundation
import Hummingbird
import LMDServeSupport
import SwiftLMRuntime
import Synchronization

private let log = AppLogger.logger(category: "SpeechRoutes")
private let signposter = AppLogger.signposter(category: "Performance")

func registerSpeechRoutes(on router: Router<BasicRequestContext>, state: BrokerState) {
  router.get("/v1/audio/voices") { request, _ async -> Response in
    let interval = signposter.beginInterval("speech.voices", id: signposter.makeSignpostID())
    defer { signposter.endInterval("speech.voices", interval) }
    do {
      let model = request.uri.queryParameters.get("model") ?? AudioSpeech.model
      let voices = try speechVoices(for: model, state: state)
      let body = try JSONEncoder().encode(SpeechRoutes(model: model, data: voices))
      return Response(
        status: .ok,
        headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(data: body)))
    } catch {
      return speechFailure(error)
    }
  }
  router.postWithDisconnectMonitor("/v1/audio/speech") { request, _ in
    let interval = signposter.beginInterval("speech.synthesize", id: signposter.makeSignpostID())
    defer { signposter.endInterval("speech.synthesize", interval) }
    do {
      let wave = try await request.body.consumeWithCancellationOnInboundClose { stream in
        var body = Data()
        for try await chunk in stream {
          guard chunk.readableBytes <= AudioSpeech.bodyLimit - body.count else {
            throw AudioSpeech.Failure.tooLarge("Limit the JSON request to 64 KiB.")
          }
          body.append(contentsOf: chunk.readableBytesView)
        }
        let speech = try AudioSpeech(body: body, acceptsLocalModels: true)
        if speech.modelID == AudioSpeech.model { return try await synthesize(speech) }
        return try await synthesizeLocalSpeech(speech, state: state)
      }
      log.notice("speech.synthesized bytes=\(wave.count, privacy: .public)")
      return Response(
        status: .ok,
        headers: [.contentType: "audio/wav"],
        body: .init(byteBuffer: ByteBuffer(data: wave)))
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      return speechFailure(error)
    }
  }
}

private struct Voice: Encodable {
  let id: String
  let name: String
  let language: String
}

// MARK: - SpeechRoutes

private struct SpeechRoutes: Encodable {
  let object = "list"
  let model: String
  let data: [Voice]
}

private func speechFailure(_ error: Error) -> Response {
  switch error {
  case AudioSpeech.Failure.invalid(let message), MediaRecognition.Failure.invalid(let message):
    return errorResponse(status: .badRequest, message: message, type: "invalid_request_error")
  case AudioSpeech.Failure.tooLarge(let message):
    return errorResponse(
      status: .contentTooLarge, message: message, type: "invalid_request_error")
  case MediaRecognition.Failure.unavailable(let message):
    return errorResponse(status: .serviceUnavailable, message: message, type: "speech_unavailable")
  default:
    log.error("speech.failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
    return errorResponse(
      status: .serviceUnavailable,
      message: "Speech synthesis is unavailable.",
      type: "speech_unavailable")
  }
}

private func speechVoices(for id: String, state: BrokerState) throws -> [Voice] {
  if id == AudioSpeech.model {
    return localVoices().map { Voice(id: $0.identifier, name: $0.name, language: $0.language) }
  }
  guard let model = state.resolve(id: id) else {
    throw AudioSpeech.Failure.invalid("Choose an installed Kokoro model.")
  }
  let roots = state.catalog.withLock { $0.roots }
  if try KittenCheckpoint.matches(model, roots: roots) {
    return try KittenCheckpoint.voices(for: model, roots: roots).map { id in
      Voice(id: id, name: id, language: "en-US")
    }
  }
  return try KokoroCheckpoint.voices(for: model, roots: roots).map { voice in
    Voice(id: voice.id, name: voice.name, language: voice.language)
  }
}

// MARK: - LocalSynthesis

private struct LocalSynthesis {
  let modelID: String
  let reservation: Int64
  let request: MediaRecognition.Request
}

private func synthesizeLocalSpeech(_ speech: AudioSpeech, state: BrokerState) async throws -> Data {
  guard let model = state.resolve(id: speech.modelID) else {
    throw AudioSpeech.Failure.invalid("Choose an installed Kokoro model.")
  }
  let roots = state.catalog.withLock { $0.roots }
  let selected: LocalSynthesis
  if try KittenCheckpoint.matches(model, roots: roots) {
    let checkpoint = try KittenCheckpoint(model: model, roots: roots, speech: speech)
    selected = LocalSynthesis(
      modelID: checkpoint.modelID,
      reservation: checkpoint.reservation,
      request: .kittenSynthesis(checkpoint.request))
  } else {
    let checkpoint = try KokoroCheckpoint(model: model, roots: roots, speech: speech)
    selected = LocalSynthesis(
      modelID: checkpoint.modelID,
      reservation: checkpoint.reservation,
      request: .synthesis(checkpoint.request))
  }
  let id = UUID()
  guard state.activity.begin(id: id, model: selected.modelID, priority: "normal", maxTokens: nil)
  else { throw MediaRecognition.Failure.unavailable("The broker is releasing model weights.") }
  var outcome = RequestActivity.Outcome.failed
  defer { state.activity.end(id: id, outcome: Task.isCancelled ? .cancelled : outcome) }
  do {
    let result = try await state.router.withTranscriptionReservation(
      modelID: selected.modelID, bytes: selected.reservation
    ) {
      state.activity.update(id: id, phase: "synthesis")
      let data = try await mediaReplyData(selected.request)
      switch try PropertyListDecoder().decode(MediaRecognition.Reply.self, from: data) {
      case .wave(let wave): return wave
      case .rejected(let failure): throw failure
      default: throw MediaRecognition.Failure.unavailable("The speech host did not return audio.")
      }
    }
    outcome = .completed
    return result
  } catch ModelRouter.RouteError.powerPaused {
    throw MediaRecognition.Failure.unavailable("The broker paused model loads for power control.")
  } catch ModelRouter.RouteError.insufficientHeadroom {
    if case .kittenSynthesis = selected.request {
      throw MediaRecognition.Failure.unavailable("Insufficient memory for this Kitten request.")
    }
    throw MediaRecognition.Failure.unavailable("Insufficient memory for this Kokoro request.")
  }
}

private func localVoices() -> [AVSpeechSynthesisVoice] {
  AVSpeechSynthesisVoice.speechVoices().filter { voice in
    voice.identifier.hasPrefix("com.apple.voice.") && !voice.voiceTraits.contains(.isPersonalVoice)
  }
}

@MainActor
private func synthesize(_ speech: AudioSpeech) async throws -> Data {
  try Task.checkCancellation()
  let voices = localVoices()
  guard !voices.isEmpty else { throw AudioSpeech.Failure.unavailable }
  guard let voice = voices.first(where: { $0.identifier == speech.voice }) else {
    throw AudioSpeech.Failure.invalid("Set voice to an id from GET /v1/audio/voices.")
  }
  let utterance = AVSpeechUtterance(string: speech.input)
  utterance.voice = voice
  utterance.rate = AVSpeechUtteranceDefaultSpeechRate * speech.speed
  let synthesizer = AVSpeechSynthesizer()
  let (stream, continuation) = AsyncThrowingStream<Data, Error>.makeStream()
  let wave = Mutex(SpeechWave())
  synthesizer.write(utterance) { @Sendable buffer in
    do {
      let result = try wave.withLock { try $0.collect(buffer) }
      if let result {
        continuation.yield(result)
        continuation.finish()
      }
    } catch {
      log.error("speech.buffer_failed")
      continuation.finish(throwing: error)
    }
  }
  let seconds = 120
  let timeout = DispatchSource.makeTimerSource()
  timeout.schedule(deadline: .now() + .seconds(seconds))
  timeout.setEventHandler {
    continuation.finish(throwing: AudioSpeech.Failure.unavailable)
  }
  timeout.activate()
  defer {
    timeout.cancel()
    synthesizer.stopSpeaking(at: .immediate)
  }
  for try await data in stream {
    try Task.checkCancellation()
    return data
  }
  throw CancellationError()
}
