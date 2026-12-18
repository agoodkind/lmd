//
//  SpeechHost.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import AppLogger
import CoreMedia
import Foundation
import LMDServeSupport
import MLX
import MLXAudioSTT
import Speech

private let log = AppLogger.logger(category: "SpeechHost")
private let signposter = AppLogger.signposter(category: "Performance")

func transcribeAudio(
  _ input: AudioTranscription.Input,
  onSegment: (@Sendable (String) async throws -> Void)? = nil
) async throws -> MediaRecognition.Reply {
  log.info("speech.started")
  try Task.checkCancellation()
  let recording = try AudioRecording(input)
  defer { recording.remove() }
  let audio = try recording.open()
  if let checkpoint = input.whisper {
    guard !input.diarize else {
      throw AudioTranscription.Failure.invalid("Use apple-speech for diarized_json.")
    }
    return try await WhisperUpload.transcribe(
      audio: audio, checkpoint: checkpoint, language: input.language, onSegment: onSegment)
  }
  if let checkpoint = input.granite {
    guard !input.diarize, onSegment == nil else {
      throw AudioTranscription.Failure.invalid("Use buffered text or JSON for Granite TurboCTC.")
    }
    return try transcribeGranite(audio, checkpoint: checkpoint)
  }
  guard #available(macOS 26, *), SpeechTranscriber.isAvailable else {
    throw AudioTranscription.Failure.unavailable(
      "On-device transcription requires macOS 26 or later and a supported device.")
  }
  let requested = input.language.map { Locale(identifier: $0) } ?? .current
  let transcriber = try await installedTranscriber(for: requested, timestamps: input.diarize)
  try Task.checkCancellation()
  let duration = Double(audio.length) / audio.processingFormat.sampleRate
  let timeline = input.diarize ? try SpeakerModels().analyze(recording.url) : nil
  return try await analyzeAudio(
    audio, with: transcriber, timeline: timeline, duration: duration, onSegment: onSegment)
}

private func transcribeGranite(
  _ audio: AVAudioFile, checkpoint: GraniteCTCCheckpoint
) throws -> MediaRecognition.Reply {
  let interval = signposter.beginInterval("speech.granite", id: signposter.makeSignpostID())
  defer { signposter.endInterval("speech.granite", interval) }
  let samples = try WhisperUpload.waveform(audio, limit: checkpoint.samples)
  do {
    let model = try GraniteSpeech5CTCModel.fromModelDirectory(checkpoint.directory)
    let transcript = try model.generate(audio: MLXArray(samples))
    let outputCount = transcript.generationTokens
    log.info("granite.completed output_count=\(outputCount, privacy: .public)")
    return .text(transcript.text)
  } catch is CancellationError {
    throw CancellationError()
  } catch GraniteSpeech5CTCError.invalidInput(let message) {
    throw AudioTranscription.Failure.invalid(message)
  } catch {
    try Task.checkCancellation()
    log.error("granite.failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
    throw AudioTranscription.Failure.unavailable(
      "Check the local Granite TurboCTC weights and tokenizer.")
  }
}

@available(macOS 26, *)
func installedTranscriber(
  for requested: Locale, timestamps: Bool, progressive: Bool = false
) async throws -> SpeechTranscriber {
  guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: requested) else {
    throw AudioTranscription.Failure.invalid("Choose a language that Apple Speech supports.")
  }
  // AssetInventory can report .supported even when SpeechTranscriber can use the locale.
  guard await SpeechTranscriber.installedLocales.contains(locale) else {
    throw AudioTranscription.Failure.unavailable(
      "Install the Apple Speech assets for \(locale.identifier) before transcribing audio.")
  }
  var preset: SpeechTranscriber.Preset = progressive ? .progressiveTranscription : .transcription
  if timestamps { preset.attributeOptions.insert(.audioTimeRange) }
  return SpeechTranscriber(locale: locale, preset: preset)
}

@available(macOS 26, *)
private func analyzeAudio(
  _ file: sending AVAudioFile,
  with transcriber: SpeechTranscriber,
  timeline: SpeakerTimeline?,
  duration: Double,
  onSegment: (@Sendable (String) async throws -> Void)?
) async throws -> MediaRecognition.Reply {
  let analyzer = SpeechAnalyzer(modules: [transcriber])
  let results = transcriber.results
  return try await withTaskCancellationHandler {
    try Task.checkCancellation()
    try await analyzer.start(inputAudioFile: file, finishAfterFile: true)
    var text = ""
    var words: [SpeakerTimeline.Word] = []
    for try await result in results where result.isFinal {
      if timeline != nil {
        words.append(contentsOf: speakerWords(in: result.text, resultRange: result.range))
      } else {
        let segment = String(result.text.characters)
        guard !segment.isEmpty else { continue }
        do {
          try await onSegment?(segment)
        } catch {
          await analyzer.cancelAndFinishNow()
          throw error
        }
        text.append(segment)
      }
    }
    try Task.checkCancellation()
    if let timeline {
      return .diarized(try timeline.transcript(words: words, duration: duration))
    }
    return .text(text.trimmingCharacters(in: .whitespacesAndNewlines))
  } onCancel: {
    Task { await analyzer.cancelAndFinishNow() }
  }
}

@available(macOS 26, *)
func speakerWords(in text: AttributedString, resultRange: CMTimeRange) -> [SpeakerTimeline.Word] {
  var runs: [(text: String, range: CMTimeRange)] = []
  var pending = ""
  for run in text.runs {
    pending += String(text[run.range].characters)
    if let time = run.audioTimeRange {
      runs.append((pending, time))
      pending = ""
    }
  }
  if let last = runs.indices.last {
    runs[last].text += pending
  } else if !pending.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
    return [
      SpeakerTimeline.Word(
        start: resultRange.start.seconds,
        end: resultRange.end.seconds,
        text: pending,
        hasWordTiming: false)
    ]
  }
  return runs.map { run in
    SpeakerTimeline.Word(start: run.range.start.seconds, end: run.range.end.seconds, text: run.text)
  }
}
