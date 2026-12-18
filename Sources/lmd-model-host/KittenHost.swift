//
//  KittenHost.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDServeSupport
import MLX
import MLXAudioCore
import MLXAudioTTS

private let log = AppLogger.logger(category: "KittenHost")
private let signposter = AppLogger.signposter(category: "Performance")

enum KittenHost {
  typealias Generate = (KittenCheckpoint.Request) async throws -> (samples: [Float], rate: Int)

  static func render(_ request: KittenCheckpoint.Request, generate: Generate = generateAudio)
    async throws -> Data
  {
    let interval = signposter.beginInterval(
      "speech.kitten_synthesize", id: signposter.makeSignpostID())
    defer { signposter.endInterval("speech.kitten_synthesize", interval) }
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
      log.error("kitten.failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
      throw MediaRecognition.Failure.unavailable(
        "Check installed Kitten weights, voices, and pronunciation assets.")
    }
  }

  private static func generateAudio(_ request: KittenCheckpoint.Request) async throws
    -> (samples: [Float], rate: Int)
  {
    let model = try await KittenTTSModel.fromLocalCheckpoint(
      request.directory, englishResources: request.resources)
    try Task.checkCancellation()
    let samples = try model.generate(
      text: request.input,
      voice: request.voice,
      speed: request.speed,
      maximumFrames: request.maximumFrames)
    return (samples.asArray(Float.self), model.sampleRate)
  }
}
