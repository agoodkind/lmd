//
//  SpeechHostTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import Foundation
import Nimble
import Speech
import XCTest

@testable import lmd_model_host

final class SpeechHostTests: XCTestCase {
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
