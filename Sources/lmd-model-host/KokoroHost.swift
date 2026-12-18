//
//  KokoroHost.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDServeSupport
import MLX
import MLXAudioCore
import MLXAudioTTS

private let log = AppLogger.logger(category: "KokoroHost")
private let signposter = AppLogger.signposter(category: "Performance")

enum KokoroHost {
  typealias Generate = (KokoroCheckpoint.Request) async throws -> (samples: [Float], rate: Int)

  static func render(_ request: KokoroCheckpoint.Request, generate: Generate = generateAudio)
    async throws -> Data
  {
    let interval = signposter.beginInterval(
      "speech.kokoro_synthesize", id: signposter.makeSignpostID())
    defer { signposter.endInterval("speech.kokoro_synthesize", interval) }
    try Task.checkCancellation()
    do {
      let audio = try await generate(request)
      try Task.checkCancellation()
      var wave = SpeechWave()
      try audio.samples.withUnsafeBufferPointer { samples in
        try wave.append(samples, sampleRate: Double(audio.rate))
      }
      return try wave.encoded()
    } catch is CancellationError {
      throw CancellationError()
    } catch AudioGenerationError.invalidInput(let message) {
      throw MediaRecognition.Failure.invalid(message)
    } catch {
      log.error("kokoro.failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
      throw MediaRecognition.Failure.unavailable(
        "Check installed Kokoro weights and pronunciation assets.")
    }
  }

  private static func generateAudio(_ request: KokoroCheckpoint.Request) async throws
    -> (samples: [Float], rate: Int)
  {
    let model = try await KokoroModel.fromLocalCheckpoint(
      request.directory, englishResources: request.resources)
    try Task.checkCancellation()
    model.speed = request.speed
    let result = try await model.generateWithDurations(
      text: request.input,
      voice: request.voice,
      language: request.language,
      maximumFrames: request.maximumFrames)
    return (result.audio.asArray(Float.self), model.sampleRate)
  }
}
