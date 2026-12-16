//
//  WhisperCheckpointTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

@testable import LMDServeSupport

final class WhisperCheckpointTests: XCTestCase {
  private func directory() throws -> URL {
    let parent = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let directory = parent.appendingPathComponent("models/mlx-community/whisper-tiny-fp16")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: parent) }
    let config = """
      {"model_type":"whisper","n_audio_state":384,"n_audio_ctx":1500,"n_mels":80,
       "n_audio_layer":4,"n_audio_head":6,"n_text_state":384,"n_text_layer":4,
       "n_text_ctx":448,"n_text_head":6,"n_vocab":51865}
      """
    let generation = """
      {"decoder_start_token_id":50258,"eos_token_id":50257,"no_timestamps_token_id":50363,
       "max_length":448,"suppress_tokens":[],"begin_suppress_tokens":[],"is_multilingual":true,
       "lang_to_id":{"<|en|>":50259},"task_to_id":{"transcribe":50359,"translate":50358}}
      """
    for (name, value) in [
      ("config.json", config), ("generation_config.json", generation),
      ("tokenizer_config.json", #"{"tokenizer_class":"WhisperTokenizer"}"#),
      ("tokenizer.json", "{}"), ("model.safetensors", "metadata-only"),
    ] {
      try Data(value.utf8).write(to: directory.appendingPathComponent(name))
    }
    return directory
  }

  private func recording(seconds: Int) throws -> AudioTranscription.Input {
    var wave = SpeechWave()
    let samples = Array(repeating: Float.zero, count: seconds * 22_050)
    try samples.withUnsafeBufferPointer { frames in
      try wave.append(frames, sampleRate: 22_050)
    }
    return try AudioTranscription.Input(
      audio: wave.encoded(), fileExtension: "wav", language: "en", diarize: false)
  }

  func testLegacyCheckpointUsesCatalogRootsAndConvertedFrameCount() throws {
    let path = try directory()
    let root = path.deletingLastPathComponent().deletingLastPathComponent()
    var index = ModelCatalog.Index(catalog: ModelCatalog(roots: [root.path]))
    let id = "mlx-community/whisper-tiny-fp16"
    let model = try XCTUnwrap(index.resolve(id: id))
    let first = try WhisperCheckpoint(
      model: model, roots: index.roots, input: recording(seconds: 1))
    let second = try WhisperCheckpoint(
      model: model, roots: index.roots, input: recording(seconds: 2))
    expect(first.modelID) == id
    expect(first.samples) == 16_000
    expect(second.reservation - first.reservation) == 2 * 16_000 * 4
    expect(first.reservation) > model.sizeBytes
    expect(index.resolve(id: "/outside/model") == nil) == true

    let input = try recording(seconds: 1)
    expect(try WhisperCheckpoint(model: model, roots: [path.path], input: input)).to(throwError())
    let tokenizer = path.appendingPathComponent("tokenizer.json")
    let outside = root.deletingLastPathComponent().appendingPathComponent("elsewhere.json")
    try FileManager.default.moveItem(at: tokenizer, to: outside)
    expect(try WhisperCheckpoint(model: model, roots: index.roots, input: input)).to(throwError())
    try FileManager.default.createSymbolicLink(at: tokenizer, withDestinationURL: outside)
    expect(try WhisperCheckpoint(model: model, roots: index.roots, input: input)).to(throwError())
  }

  func testWhisperMultipartPreservesTheSelectedModelAcrossBothHostCommands() async throws {
    let path = try directory()
    let root = path.deletingLastPathComponent().deletingLastPathComponent()
    let index = ModelCatalog.Index(catalog: ModelCatalog(roots: [root.path]))
    let id = "mlx-community/whisper-tiny-fp16"
    let bytes = try recording(seconds: 1).audio
    for format in ["json", "text", "stream"] {
      var body = Data()
      for (name, value) in [
        ("model", id), ("language", "en"), ("stream", format == "stream" ? "true" : "false"),
        ("response_format", format == "text" ? "text" : "json"),
      ] {
        let header = "--file\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n"
        body.append(contentsOf: (header + value + "\r\n").utf8)
      }
      let header = "--file\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\""
      body.append(contentsOf: (header + "\r\n\r\n").utf8)
      body.append(bytes)
      body.append(contentsOf: "\r\n--file--\r\n".utf8)
      let upload = try AudioTranscription.parse(
        contentType: "multipart/form-data; boundary=file", body: body
      ) { requested, input in
        let model = try XCTUnwrap(index.find(id: requested))
        return try WhisperCheckpoint(model: model, roots: index.roots, input: input)
      }
      let encoder = PropertyListEncoder()
      let decoder = PropertyListDecoder()
      expect(upload.streaming) == (format == "stream")
      expect(upload.input.whisper?.modelID) == id
      if upload.streaming {
        let command = RealtimeSpeech.Command.upload(upload.input)
        expect(try decoder.decode(RealtimeSpeech.Command.self, from: encoder.encode(command)))
          == command
      } else {
        let data = try encoder.encode(MediaRecognition.Request.recording(upload.input))
        let decoded = try decoder.decode(MediaRecognition.Request.self, from: data)
        guard case .recording(let input) = decoded else {
          fail("Expected a recording.")
          return
        }
        expect(input) == upload.input
        let reply = try await AudioTranscription.handle(upload) { _ in .text("Café.") }
        let expected = format == "text" ? "Café." : #"{"text":"Café."}"#
        expect(String(data: reply.body, encoding: .utf8)) == expected
      }
    }
  }

  func testRejectsInvalidFrameCountsAndSampleRates() {
    for rate in [0, -1, Double.infinity, Double.nan] {
      expect(try AudioRecording.sampleCount(frames: 1, rate: rate)).to(throwError())
    }
    expect(try AudioRecording.sampleCount(frames: 0, rate: 16_000)).to(throwError())
    expect(try AudioRecording.sampleCount(frames: Int64.max, rate: 1)).to(throwError())
  }
}
