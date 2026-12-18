//
//  SpeechHostTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import CoreMedia
import Foundation
import Nimble
import Speech
import XCTest

@testable import LMDServeSupport
@testable import lmd_model_host

final class SpeechHostTests: XCTestCase {
  func testDiarizationPreservesFinalSpeechWithoutWordTimes() throws {
    guard #available(macOS 26, *) else { throw XCTSkip("Apple Speech needs macOS 26.") }
    func range(_ start: Double, _ end: Double) -> CMTimeRange {
      CMTimeRange(
        start: CMTime(seconds: start, preferredTimescale: 100),
        end: CMTime(seconds: end, preferredTimescale: 100))
    }
    let frames = SpeakerTimeline.frames
    let dimensions = SpeakerTimeline.dimensions
    var masks = [Float](repeating: 0, count: SpeakerTimeline.channels * frames)
    for frame in 0..<frames {
      if frame < frames * 2 / 3 { masks[frame] = 1 }
      if frame >= frames / 3 { masks[frames + frame] = 1 }
    }
    var embeddings = [Float](repeating: 0, count: SpeakerTimeline.channels * dimensions)
    embeddings[0] = 1
    embeddings[dimensions + 1] = 1
    var timeline = SpeakerTimeline()
    try timeline.append(masks: masks, embeddings: embeddings)

    var first = AttributedString("The first speaker.")
    first.audioTimeRange = range(1, 2)
    let overlap = AttributedString(" Words from the overlap.")
    var last = AttributedString(" The second speaker.")
    last.audioTimeRange = range(8, 9)
    let unattributed = speakerWords(in: overlap, resultRange: range(4, 6))
    let words =
      speakerWords(in: first, resultRange: range(1, 2))
      + unattributed + speakerWords(in: last, resultRange: range(8, 9))
    let transcript = try timeline.transcript(words: words, duration: 10)
    expect(transcript.text) == "The first speaker. Words from the overlap. The second speaker."
    expect(transcript.segments.map(\.speaker)) == ["speaker_0", "unknown", "speaker_1"]
    expect(transcript.segments.map(\.start)) == [1, 4, 8]
    expect(transcript.segments.map(\.end)) == [2, 6, 9]
    expect(transcript.speakerActivity?.map(\.speaker)) == ["speaker_0", "speaker_1"]

    let untimed = try timeline.transcript(words: unattributed, duration: 10)
    expect(untimed.text) == "Words from the overlap."
    expect(untimed.segments.map(\.speaker)) == ["unknown"]
  }

  func testInstalledTranscriberAcceptsAnAvailableLocale() async throws {
    guard #available(macOS 26, *), SpeechTranscriber.isAvailable,
      let locale = await SpeechTranscriber.installedLocales.first
    else { throw XCTSkip("Apple Speech needs an installed locale.") }
    for timestamps in [false, true] {
      let transcriber = try await installedTranscriber(for: locale, timestamps: timestamps)
      expect(transcriber.selectedLocales).to(contain(locale))
    }
  }

  func testWhisperStreamsCompletedSegmentsWithoutRepeatingTheFinalText() async throws {
    let parts = AsyncStream<String>.makeStream()
    let send: WhisperUpload.Send = { segment in parts.continuation.yield(segment) }
    let text = try await WhisperUpload.recognize(onSegment: send) { channel in
      channel.yield("  Hello ")
      channel.yield("world! ")
      channel.yield("東京")
      channel.yield("です。  ")
      return "Hello world! 東京です。"
    }
    parts.continuation.finish()
    var sent = [String]()
    for await part in parts.stream { sent.append(part) }
    expect(sent) == ["Hello", " world!", " 東京", "です。"]
    expect(sent.joined()) == text
  }

  func testWhisperStopsGenerationOnBrokenOutput() async throws {
    let closed = AsyncStream<Void>.makeStream()
    let send: WhisperUpload.Send = { _ in throw CancellationError() }
    do {
      _ = try await WhisperUpload.recognize(onSegment: send) { channel in
        defer { closed.continuation.finish() }
        let gate = AsyncStream<Void>.makeStream()
        defer { gate.continuation.finish() }
        channel.yield("complete")
        var pending = gate.stream.makeAsyncIterator()
        _ = await pending.next()
        try Task.checkCancellation()
        return "unexpected"
      }
      fail("The producer must stop when delivery fails.")
    } catch {
      guard error is CancellationError else { throw error }
      var finished = closed.stream.makeAsyncIterator()
      let stopped = await finished.next() == nil
      expect(stopped) == true
    }
  }

  func testWhisperConvertsStereoAndEnforcesTheAdmittedFrameCount() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString + ".aiff")
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    let source = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 22_050, channels: 2))
    try autoreleasepool {
      let writer = try AVAudioFile(forWriting: url, settings: source.settings)
      let audio = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: source, frameCapacity: 2_205))
      audio.frameLength = audio.frameCapacity
      let channels = try XCTUnwrap(audio.floatChannelData)
      channels[0].update(repeating: 0, count: Int(audio.frameLength))
      channels[1].update(repeating: 0.5, count: Int(audio.frameLength))
      try writer.write(from: audio)
    }
    let samples = try WhisperUpload.waveform(AVAudioFile(forReading: url), limit: 1_600)
    expect(samples.count) == 1_600
    expect(samples.allSatisfy(\.isFinite)) == true
    expect(samples[800]) > 0
    expect(try WhisperUpload.waveform(AVAudioFile(forReading: url), limit: 1_599)).to(throwError())
  }

  func testSpeakerConverterFinishesAPartialWindowAtEndOfFile() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString + ".aiff")
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    let source = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 22_050, channels: 1))
    try autoreleasepool {
      let writer = try AVAudioFile(forWriting: url, settings: source.settings)
      let audio = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: source, frameCapacity: 2_205))
      audio.frameLength = audio.frameCapacity
      let channel = try XCTUnwrap(audio.floatChannelData?.pointee)
      channel.update(repeating: 0, count: Int(audio.frameLength))
      try writer.write(from: audio)
    }
    let input = try AVAudioFile(forReading: url)
    let target = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let converter = try XCTUnwrap(AVAudioConverter(from: input.processingFormat, to: target))
    let window = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: target, frameCapacity: 160_000))
    let finished = try SpeakerModels.convert(input, with: converter, into: window)
    expect(finished) == true
    expect(window.frameLength) == 1_600
  }
}
