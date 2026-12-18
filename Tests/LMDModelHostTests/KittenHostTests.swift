//
//  KittenHostTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import Foundation
import Nimble
import SwiftLMRuntime
import XCTest

@testable import LMDServeSupport
@testable import lmd_model_host

final class KittenHostTests: XCTestCase {
  private struct Reference: Decodable {
    let sampleRate: Int
    let channels: Int
    let bitsPerSample: Int
    let frames: Int
    let reservationBytes: Int64
    let canonicalVoice: String
  }

  func testCancellationStopsKittenBeforeGeneration() async {
    let directory = FileManager.default.temporaryDirectory
    let request = KittenCheckpoint.Request(
      directory: directory,
      resources: directory,
      input: "hello",
      voice: "Bella",
      speed: 1,
      maximumFrames: 4)
    let cancelled = await Task {
      withUnsafeCurrentTask { $0?.cancel() }
      do {
        _ = try await KittenHost.render(request) { _ in
          fail("Kitten generation must not start after cancellation.")
          return ([], 24_000)
        }
        return false
      } catch is CancellationError {
        return true
      } catch {
        fail("Expected Kitten synthesis cancellation, received \(error).")
        return false
      }
    }.value
    expect(cancelled) == true
  }

  func testDiscoveredKittenAliasProducesTheExportedWAVFormatAndReservation() async throws {
    let environment = ProcessInfo.processInfo.environment
    guard
      let path = environment["LMD_KITTEN_TTS_FIXTURE_DIR"]
        ?? environment["TEST_RUNNER_LMD_KITTEN_TTS_FIXTURE_DIR"]
    else { throw XCTSkip("Export the reduced Kitten fixture before running this test.") }
    let fixture = URL(fileURLWithPath: path, isDirectory: true)
    let models = fixture.appendingPathComponent("models", isDirectory: true)
    let index = ModelCatalog.Index(catalog: ModelCatalog(roots: [models.path]))
    let body = try Data(contentsOf: fixture.appendingPathComponent("speech-request.json"))
    let speech = try AudioSpeech(body: body, acceptsLocalModels: true)
    let model = try XCTUnwrap(index.find(id: speech.modelID))
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let reference = try decoder.decode(
      Reference.self, from: Data(contentsOf: fixture.appendingPathComponent("expected.json")))
    expect(try KittenCheckpoint.matches(model, roots: index.roots)) == true
    expect(try KittenCheckpoint.voices(for: model, roots: index.roots))
      == [
        speech.voice, reference.canonicalVoice,
      ].sorted()
    let checkpoint = try KittenCheckpoint(model: model, roots: index.roots, speech: speech)
    expect(checkpoint.request.voice) == speech.voice
    expect(checkpoint.reservation) == reference.reservationBytes

    let input = MediaRecognition.Request.kittenSynthesis(checkpoint.request)
    let data = try PropertyListEncoder().encode(input)
    guard
      case .kittenSynthesis(let request) = try PropertyListDecoder().decode(
        MediaRecognition.Request.self, from: data)
    else {
      fail("Expected a Kitten synthesis request.")
      return
    }
    expect(input.isSynthesis) == true
    let wave = try await KittenHost.render(request)
    try verifyWave(wave, reference: reference)
  }

  private func verifyWave(_ wave: Data, reference: Reference) throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString + ".wav")
    try wave.write(to: url, options: .withoutOverwriting)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    let audio = try AVAudioFile(forReading: url)
    expect(audio.fileFormat.channelCount) == AVAudioChannelCount(reference.channels)
    expect(audio.fileFormat.sampleRate) == Double(reference.sampleRate)
    expect(audio.fileFormat.streamDescription.pointee.mBitsPerChannel)
      == UInt32(reference.bitsPerSample)
    expect(audio.length) == Int64(reference.frames)
  }
}
