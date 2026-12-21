//
//  WhisperRealtimeDecoder.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDServeSupport
import MLX
import MLXAudioSTT

private let log = AppLogger.logger(category: "WhisperRealtime")
private let signposter = AppLogger.signposter(category: "Performance")

func recognizeWhisperStream(
  checkpoint: WhisperCheckpoint, language: String?, io: RealtimePipe
) async throws {
  let interval = signposter.beginInterval(
    "speech.whisper_realtime", id: signposter.makeSignpostID())
  defer { signposter.endInterval("speech.whisper_realtime", interval) }
  guard checkpoint.samples == RealtimeSpeech.whisperWindowSamples else {
    throw MediaRecognition.Failure.invalid("Use one 30-second realtime Whisper decoding window.")
  }
  try Task.checkCancellation()
  do {
    let model = try await WhisperModel.fromDirectory(checkpoint.directory)
    try Task.checkCancellation()
    let decoder = WhisperRealtimeDecoder(
      model: model, parameters: STTGenerateParameters(language: language))
    try await io.write(RealtimeSpeech.Event.ready)
    log.info("whisper.realtime_ready")
    try await decoder.run(io: io, windowSamples: checkpoint.samples)
  } catch is CancellationError {
    throw CancellationError()
  } catch WhisperError.invalidInput(let message) {
    throw MediaRecognition.Failure.invalid(message)
  } catch let failure as MediaRecognition.Failure {
    throw failure
  } catch {
    log.error(
      "whisper.realtime_failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
    throw MediaRecognition.Failure.unavailable("Check the local Whisper weights and tokenizer.")
  }
}

// MARK: - WhisperRealtimeDecoder

private struct WhisperRealtimeDecoder {
  let model: WhisperModel
  let parameters: STTGenerateParameters

  func run(io: RealtimePipe, windowSamples: Int) async throws {
    let bytesPerSample = MemoryLayout<Int16>.size
    let windowSize = windowSamples * bytesPerSample
    var window = Data()
    window.reserveCapacity(windowSize)
    var emitted = false
    while let command = try await io.read(RealtimeSpeech.Command.self) {
      try Task.checkCancellation()
      switch command {
      case .audio(let data):
        guard !data.isEmpty, data.count <= RealtimeSpeech.maximumChunkBytes,
          data.count.isMultiple(of: bytesPerSample)
        else { throw MediaRecognition.Failure.invalid("Send complete mono PCM16 samples.") }
        var remaining = data[...]
        while !remaining.isEmpty {
          let count = min(windowSize - window.count, remaining.count)
          window.append(contentsOf: remaining.prefix(count))
          remaining = remaining.dropFirst(count)
          if window.count == windowSize {
            emitted = try await publish(window, after: emitted, io: io)
            window.removeAll(keepingCapacity: true)
          }
        }
      case .stop:
        if !window.isEmpty { _ = try await publish(window, after: emitted, io: io) }
        return
      default:
        throw MediaRecognition.Failure.invalid("Start the Whisper transcription session only once.")
      }
    }
    throw CancellationError()
  }

  private func publish(_ audio: Data, after emitted: Bool, io: RealtimePipe) async throws -> Bool {
    try Task.checkCancellation()
    let stride = MemoryLayout<Int16>.size
    let scale = Float(Int16.max) + 1
    let waveform = audio.withUnsafeBytes { bytes in
      Swift.stride(from: 0, to: bytes.count, by: stride).map { offset in
        let sample = bytes.loadUnaligned(fromByteOffset: offset, as: Int16.self)
        return Float(Int16(littleEndian: sample)) / scale
      }
    }
    let result = try model.generate(audio: MLXArray(waveform), generationParameters: parameters)
    try Task.checkCancellation()
    let text = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !text.isEmpty else { return emitted }
    let fragment = emitted ? " " + text : text
    try await io.write(RealtimeSpeech.Event.delta(fragment))
    return true
  }
}
