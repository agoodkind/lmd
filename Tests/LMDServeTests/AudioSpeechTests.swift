//
//  AudioSpeechTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class AudioSpeechTests: XCTestCase {
  func testAcceptsLocalVoiceAndWAV() throws {
    let body =
      #"{"model":"apple-tts","input":"Hi","voice":"a","speed":1.25,"response_format":"wav"}"#
    let speech = try AudioSpeech(body: Data(body.utf8))
    expect(speech.input) == "Hi"
    expect(speech.voice) == "a"
    expect(speech.speed) == 1.25
  }

  func testRejectsUnsupportedSettings() {
    for field in [
      #""response_format":"mp3""#, #""stream_format":"sse""#, #""speed":3"#,
      #""instructions":"sing""#,
    ] {
      let body = #"{"model":"apple-tts","input":"Hello","voice":"local",\#(field)}"#
      expect(try AudioSpeech(body: Data(body.utf8))).to(throwError())
    }
  }

  func testSynthesizerEndBuffersFinishTheWaveWithoutAddingSamples() throws {
    let format = try XCTUnwrap(
      AVAudioFormat(standardFormatWithSampleRate: 22_050, channels: 1))
    let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 2))
    let channel = try XCTUnwrap(buffer.floatChannelData).pointee
    channel[0] = 1
    channel[1] = -1
    for length: AVAudioFrameCount in [0, 1] {
      var wave = SpeechWave()
      buffer.frameLength = 2
      expect(try wave.collect(buffer)) == nil
      buffer.frameLength = length
      let result = try XCTUnwrap(wave.collect(buffer))
      expect(Array(result[40...])) == [4, 0, 0, 0, 255, 127, 1, 128]
    }
  }

  func testEncodesMonoPCMAndLimitsOutput() throws {
    var wave = SpeechWave(limit: 6)
    try [Float(-1), 0, 1].withUnsafeBufferPointer { frames in
      try wave.append(frames, sampleRate: 22_050)
    }
    let data = try wave.encoded()
    expect(String(data: data.prefix(4), encoding: .utf8)) == "RIFF"
    expect(String(data: data[8..<16], encoding: .utf8)) == "WAVEfmt "
    expect(Array(data[24..<28])) == [34, 86, 0, 0]
    expect(Array(data[40...])) == [6, 0, 0, 0, 1, 128, 0, 0, 255, 127]
    expect {
      try [Float(0)].withUnsafeBufferPointer { try wave.append($0, sampleRate: 22_050) }
    }.to(throwError())
  }
}
