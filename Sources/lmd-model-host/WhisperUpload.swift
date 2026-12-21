//
//  WhisperUpload.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import AppLogger
import Foundation
import LMDServeSupport
import MLX
import MLXAudioSTT

private let log = AppLogger.logger(category: "WhisperUpload")

enum WhisperUpload {
  typealias Send = @Sendable (String) async throws -> Void
  typealias Generate = @Sendable (AsyncStream<String>.Continuation) async throws -> String

  static func transcribe(
    audio: sending AVAudioFile,
    checkpoint: WhisperCheckpoint,
    language: String?,
    onSegment: Send?
  ) async throws -> MediaRecognition.Reply {
    let samples = try waveform(audio, limit: checkpoint.samples)
    do {
      let text = try await recognize(onSegment: onSegment) { channel in
        try Task.checkCancellation()
        let model = try await WhisperModel.fromDirectory(checkpoint.directory)
        try Task.checkCancellation()
        let publish: (STTSegment) -> Void = { segment in
          if onSegment != nil { channel.yield(segment.rawText) }
        }
        let result = try model.generate(
          audio: MLXArray(samples),
          generationParameters: STTGenerateParameters(language: language),
          onSegment: publish)
        recordCompletion(
          segments: result.segments.count,
          inputCount: result.promptTokens,
          outputCount: result.generationTokens)
        return result.text
      }
      return .text(text)
    } catch is CancellationError {
      throw CancellationError()
    } catch WhisperError.invalidInput(let message) {
      throw AudioTranscription.Failure.invalid(message)
    } catch let error as AudioTranscription.Failure {
      throw error
    } catch {
      try Task.checkCancellation()
      log.error("whisper.failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
      throw AudioTranscription.Failure.unavailable("Check the local Whisper weights and tokenizer.")
    }
  }

  private static func recordCompletion(segments: Int, inputCount: Int, outputCount: Int) {
    log.info(
      "whisper.completed segments=\(segments, privacy: .public) input_count=\(inputCount, privacy: .public) output_count=\(outputCount, privacy: .public)"
    )
  }

  static func waveform(_ file: AVAudioFile, limit: Int) throws -> [Float] {
    let rate = RealtimeSpeech.sampleRate
    guard limit > 0, limit <= Int32.max,
      let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
      let converter = AVAudioConverter(from: file.processingFormat, to: format)
    else {
      throw AudioTranscription.Failure.invalid("Cannot convert the recording to 16 kHz mono.")
    }
    converter.downmix = file.processingFormat.channelCount > 1
    var samples = [Float]()
    samples.reserveCapacity(limit)
    while true {
      try Task.checkCancellation()
      let capacity = AVAudioFrameCount(min(Int(rate), limit - samples.count + 1))
      guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
        throw AudioTranscription.Failure.unavailable("Cannot allocate the recording buffer.")
      }
      let finished = try SpeakerModels.convert(file, with: converter, into: output)
      let count = Int(output.frameLength)
      guard count <= limit - samples.count, let channel = output.floatChannelData?.pointee else {
        throw AudioTranscription.Failure.invalid("The recording exceeds its declared duration.")
      }
      let chunk = UnsafeBufferPointer(start: channel, count: count)
      guard chunk.allSatisfy(\.isFinite) else {
        throw AudioTranscription.Failure.invalid("Provide finite audio samples.")
      }
      samples.append(contentsOf: chunk)
      if finished { break }
    }
    guard !samples.isEmpty else {
      throw AudioTranscription.Failure.invalid("The recording does not contain audio samples.")
    }
    return samples
  }

  // A synchronous MLX callback publishes each completed timestamp segment once.
  static func recognize(onSegment: Send?, generate: @escaping Generate) async throws -> String {
    let channel = AsyncStream<String>.makeStream()
    async let result = produce(channel.continuation, generate: generate)
    var emitted = false
    var pending = ""
    for await raw in channel.stream {
      try Task.checkCancellation()
      guard let onSegment else { continue }
      let content = raw.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !content.isEmpty, let range = raw.range(of: content) else { continue }
      let delta = emitted ? pending + String(raw[..<range.upperBound]) : content
      pending = String(raw[range.upperBound...])
      try await onSegment(delta)
      emitted = true
    }
    let text = try await result
    try Task.checkCancellation()
    return text
  }

  private static func produce(
    _ continuation: AsyncStream<String>.Continuation, generate: Generate
  ) async throws -> String {
    defer { continuation.finish() }
    return try await generate(continuation)
  }
}
