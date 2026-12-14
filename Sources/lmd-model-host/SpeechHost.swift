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
import Speech

private let log = AppLogger.logger(category: "SpeechHost")
private let privateDirectoryMode = 0o700

func transcribeAudio(
  _ input: AudioTranscription.Input,
  onSegment: (@Sendable (String) async throws -> Void)? = nil
) async throws -> MediaRecognition.Reply {
  log.info("speech.started")
  guard #available(macOS 26, *), SpeechTranscriber.isAvailable else {
    throw AudioTranscription.Failure.unavailable(
      "On-device transcription requires macOS 26 or later and a supported device.")
  }
  let requested = input.language.map { Locale(identifier: $0) } ?? .current
  let transcriber = try await installedTranscriber(for: requested, timestamps: input.diarize)
  try Task.checkCancellation()
  let manager = FileManager.default
  let directory = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try manager.createDirectory(
    at: directory,
    withIntermediateDirectories: false,
    attributes: [.posixPermissions: privateDirectoryMode])
  defer {
    do {
      try manager.removeItem(at: directory)
    } catch {
      log.error("speech.cleanup_failed path=\(directory.path, privacy: .public)")
    }
  }
  let url = directory.appendingPathComponent("recording").appendingPathExtension(
    input.fileExtension)
  try input.audio.write(to: url, options: .withoutOverwriting)
  let audio: AVAudioFile
  do {
    audio = try AVAudioFile(forReading: url)
  } catch {
    throw AudioTranscription.Failure.invalid("Provide an audio file that macOS can decode.")
  }
  guard audio.length > 0 else {
    throw AudioTranscription.Failure.invalid("The recording does not contain audio samples.")
  }
  let duration = Double(audio.length) / audio.processingFormat.sampleRate
  let timeline = input.diarize ? try SpeakerModels().analyze(url) : nil
  return try await analyzeAudio(
    audio, with: transcriber, timeline: timeline, duration: duration, onSegment: onSegment)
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
        words.append(contentsOf: try timedWords(result.text))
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
private func timedWords(_ text: AttributedString) throws -> [SpeakerTimeline.Word] {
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
    throw AudioTranscription.Failure.unavailable("Apple Speech did not return audio timestamps.")
  }
  return runs.map { run in
    SpeakerTimeline.Word(start: run.range.start.seconds, end: run.range.end.seconds, text: run.text)
  }
}
