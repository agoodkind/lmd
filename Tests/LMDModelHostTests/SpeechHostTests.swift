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
