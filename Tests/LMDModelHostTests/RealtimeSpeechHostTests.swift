//
//  RealtimeSpeechHostTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import Foundation
import Nimble
import XCTest

@testable import lmd_model_host

final class RealtimeSpeechHostTests: XCTestCase {
  func testPCM16PreservesLittleEndianSamplesAndRejectsInvalidChunks() throws {
    let format = try RealtimePCM.inputFormat()
    let pcm = try RealtimePCM(source: format, target: format)
    let chunk = try pcm.convert(Data([0x34, 0x12, 0x00, 0x80]))
    let audio = try XCTUnwrap(chunk.first)
    expect(audio.frameLength) == 2
    expect(audio.format.sampleRate) == 16_000
    expect(audio.format.channelCount) == 1
    let samples = try XCTUnwrap(audio.int16ChannelData?.pointee)
    expect(samples[0]) == 0x1234
    expect(samples[1]) == Int16.min

    let maximum = 256 * 1_024
    let full = try pcm.convert(Data(count: maximum))
    expect(full.first?.frameLength) == 131_072
    for length in [0, 1, maximum + 2] {
      expect { try pcm.convert(Data(count: length)) }.to(throwError())
    }
    let tail = try pcm.convert(nil)
    expect(tail).to(beEmpty())
  }

  func testResamplingPreservesTheAudioDurationAcrossChunksAndStop() throws {
    let source = try RealtimePCM.inputFormat()
    let target = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1))
    let samples = (0..<16_000).map { Int16($0 % 201 - 100) }
    let data = samples.withUnsafeBytes { Data($0) }

    func resample(_ chunks: [Data]) throws -> [Float] {
      let pcm = try RealtimePCM(source: source, target: target)
      var output: [Float] = []
      for input in chunks.map(Optional.some) + [nil] {
        for buffer in try pcm.convert(input) {
          expect(buffer.format) == target
          let channel = try XCTUnwrap(buffer.floatChannelData?.pointee)
          output += UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))
        }
      }
      return output
    }

    let whole = try resample([data])
    let split = try resample([data.prefix(2), data[2..<16_000], data.suffix(16_000)])
    expect(whole.count) == 24_000
    expect(whole.contains { $0 != 0 }) == true
    expect(split) == whole
  }
}
