//
//  GraniteCTCUploadTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDServeSupport
import Nimble
import SwiftLMRuntime
import XCTest

@testable import lmd_model_host

final class GraniteCTCUploadTests: XCTestCase {
  private static let modelID = "fixture/granite-ctc"

  func testCatalogAdmissionAccountsForFullBufferAndRejectsStreaming() throws {
    let models = try metadataFixture()
    let short = try Self.upload(in: models, audio: Self.recording(samples: 1_600))
    let long = try Self.upload(in: models, audio: Self.recording(samples: 16_000))
    let first = try XCTUnwrap(short.input.granite)
    let second = try XCTUnwrap(long.input.granite)
    expect(first.modelID) == Self.modelID
    expect(first.samples) == 1_600
    expect(second.samples) == 16_000
    expect(second.reservation) > first.reservation
    expect(short.input.whisper) == nil
    expect(short.input.localReservation?.bytes) == first.reservation
    expect(try Self.upload(in: models, audio: Self.recording(samples: 1_600), stream: true)).to(
      throwError(AudioTranscription.Failure.invalid("Set stream to false for Granite TurboCTC.")))
    expect(try Self.upload(in: models, audio: Self.recording(samples: 1_600), language: "es")).to(
      throwError(AudioTranscription.Failure.invalid("Select English for Granite TurboCTC.")))
  }

  func testExportedGraniteCheckpointTranscribesBufferedUpload() async throws {
    let environment = ProcessInfo.processInfo.environment
    guard
      let path = environment["LMD_GRANITE_CTC_FIXTURE_DIR"]
        ?? environment["TEST_RUNNER_LMD_GRANITE_CTC_FIXTURE_DIR"]
    else { throw XCTSkip("Export the reduced Granite fixture before running this test.") }
    let root = URL(fileURLWithPath: path, isDirectory: true)
    let audio = try Data(contentsOf: root.appendingPathComponent("recording.wav"))
    let upload = try Self.upload(in: root.appendingPathComponent("models"), audio: audio)
    let response = try await AudioTranscription.handle(upload) { input in
      try await transcribeAudio(input)
    }
    expect(response.contentType) == "application/json"
    let expected = try Data(contentsOf: root.appendingPathComponent("transcription-expected.json"))
    expect(response.body) == expected
  }

  private static func upload(
    in root: URL, audio: Data, stream: Bool = false, language: String = "en"
  ) throws -> AudioTranscription.Upload {
    let catalog = ModelCatalog.Index(catalog: ModelCatalog(roots: [root.path]))
    var body = Data()
    for (field, value) in [("model", modelID), ("stream", String(stream)), ("language", language)] {
      let header = "--file\r\nContent-Disposition: form-data; name=\"\(field)\"\r\n\r\n"
      body.append(contentsOf: (header + value + "\r\n").utf8)
    }
    let header = "--file\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\""
    body.append(contentsOf: (header + "\r\n\r\n").utf8)
    body.append(audio)
    body.append(contentsOf: "\r\n--file--\r\n".utf8)
    return try AudioTranscription.parseLocal(
      contentType: "multipart/form-data; boundary=file", body: body
    ) { requested, input in
      let model = try XCTUnwrap(catalog.find(id: requested))
      return try LocalTranscriptionCheckpoint(model: model, roots: catalog.roots, input: input)
    }
  }

  private func metadataFixture() throws -> URL {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let model = root.appendingPathComponent(Self.modelID)
    try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let config = """
      {"model_type":"granite_speech5_ctc","vocab_size":4,"encoder_config":{"vocab_size":4,
       "hidden_size":16,"intermediate_size":32,"num_hidden_layers":4,"num_attention_heads":2,
       "num_mel_bins":4,"head_dim":8,"context_size":8,"max_position_embeddings":16,
       "conv_kernel_size":3}}
      """
    let tokenizer = """
      {"model":{"type":"BPE","vocab":{"<blank>":0,"▁fixture":1,"x":2,"y":3}}}
      """
    for (name, value) in [
      ("config.json", config), ("tokenizer.json", tokenizer),
      ("model.safetensors", "metadata fixture"),
    ] {
      try Data(value.utf8).write(to: model.appendingPathComponent(name))
    }
    return root
  }

  private static func recording(samples: Int) throws -> Data {
    var wave = SpeechWave()
    let frames = [Float](repeating: 0.25, count: samples)
    try frames.withUnsafeBufferPointer { try wave.append($0, sampleRate: 16_000) }
    return try wave.encoded()
  }
}
