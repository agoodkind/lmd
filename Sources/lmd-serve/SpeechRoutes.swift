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
import Synchronization

private let log = AppLogger.logger(category: "SpeechRoutes")
private let signposter = AppLogger.signposter(category: "Performance")

func registerSpeechRoutes(on router: Router<BasicRequestContext>) {
  router.get("/v1/audio/voices") { _, _ async throws -> Response in
    let interval = signposter.beginInterval("speech.voices", id: signposter.makeSignpostID())
    defer { signposter.endInterval("speech.voices", interval) }
    let voices = localVoices().map { voice in
      Voice(id: voice.identifier, name: voice.name, language: voice.language)
    }
    let body = try JSONEncoder().encode(SpeechRoutes(data: voices))
    return Response(
      status: .ok,
      headers: [.contentType: "application/json"],
      body: .init(byteBuffer: ByteBuffer(data: body)))
  }
  router.post("/v1/audio/speech") { request, _ async throws -> Response in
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
        return try await synthesize(AudioSpeech(body: body))
      }
      log.notice("speech.synthesized bytes=\(wave.count, privacy: .public)")
      return Response(
        status: .ok,
        headers: [.contentType: "audio/wav"],
        body: .init(byteBuffer: ByteBuffer(data: wave)))
    } catch AudioSpeech.Failure.invalid(let message) {
      return errorResponse(status: .badRequest, message: message, type: "invalid_request_error")
    } catch AudioSpeech.Failure.tooLarge(let message) {
      return errorResponse(
        status: .contentTooLarge, message: message, type: "invalid_request_error")
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.error(
        "speech.synthesis_failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
      return errorResponse(
        status: .serviceUnavailable,
        message: "macOS could not synthesize this speech.",
        type: "speech_unavailable")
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
  let model = AudioSpeech.model
  let data: [Voice]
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
      let result = try wave.withLock { try collect(buffer, into: &$0) }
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

private func collect(_ buffer: AVAudioBuffer, into wave: inout SpeechWave) throws -> Data? {
  guard let pcm = buffer as? AVAudioPCMBuffer else { throw AudioSpeech.Failure.unavailable }
  if pcm.frameLength == 0 { return try wave.encoded() }
  guard pcm.format.channelCount == 1, let channel = pcm.floatChannelData else {
    throw AudioSpeech.Failure.unavailable
  }
  try wave.append(
    UnsafeBufferPointer(start: channel.pointee, count: Int(pcm.frameLength)),
    sampleRate: pcm.format.sampleRate)
  return nil
}
