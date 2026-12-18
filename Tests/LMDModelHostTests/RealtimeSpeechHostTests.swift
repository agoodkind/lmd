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
import Synchronization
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

  func testCancellationDiscardsBufferedAudioBeforeFinalizing() async throws {
    let source = try RealtimePCM.inputFormat()
    let target = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1))
    let chunk = Data(count: 32_000)
    let reads = Mutex(0)
    let input = try RealtimeSpeechHost(
      source: source,
      target: target,
      makeInput: { $0.frameLength },
      readCommand: {
        reads.withLock { count in
          count += 1
          return count == 1 ? .audio(chunk) : .stop
        }
      })
    let first = await input.next()
    expect(first) == 4_096
    expect(reads.withLock { $0 }) == 1

    let returnedAfterCancellation = await Task {
      withUnsafeCurrentTask { $0?.cancel() }
      return await input.next() != nil
    }.value
    expect(returnedAfterCancellation) == false
    expect(reads.withLock { $0 }) == 1
    do {
      try await input.requireStop()
      fail("Expected cancellation before finalization.")
    } catch {
      guard error is CancellationError else { throw error }
    }
  }
}
