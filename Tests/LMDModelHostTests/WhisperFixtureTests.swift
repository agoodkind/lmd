//
//  WhisperFixtureTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDServeSupport
import MLX
import MLXAudioSTT
import Nimble
import SwiftLMRuntime
import XCTest

@testable import lmd_model_host

final class WhisperFixtureTests: XCTestCase {
  private static let modelID = "lmd-fixtures/whisper-upload"
  private static let boundary = "lmd-whisper-fixture"
  private static let transcript = "fixture"
  private static let frameCount = 1_600

  func testLocalWhisperCheckpointTranscribesDiscoveredUpload() async throws {
    let environment = ProcessInfo.processInfo.environment
    let path =
      environment["LMD_WHISPER_FIXTURE_DIR"] ?? environment["TEST_RUNNER_LMD_WHISPER_FIXTURE_DIR"]
    let directory = try Self.createDirectory(exportPath: path)
    if path == nil {
      addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    }
    try await Device.withDefaultDevice(.cpu) {
      try await Self.verifyUpload(in: directory)
    }
  }

  func testEnglishOnlyWhisperAcceptsExplicitEnglishWithoutALanguageMarker() async throws {
    let directory = try Self.createDirectory(exportPath: nil)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    try await Device.withDefaultDevice(.cpu) {
      try Self.writeCheckpoint(to: directory)
      let model = try await WhisperModel.fromDirectory(directory)
      let audio = MLXArray.zeros([Self.frameCount])
      let automatic = try model.generate(audio: audio)
      let explicit = try model.generate(
        audio: audio, generationParameters: STTGenerateParameters(language: "en"))
      expect(automatic.text) == Self.transcript
      expect(explicit.text) == automatic.text
      expect(explicit.segments) == automatic.segments
      expect(explicit.promptTokens) == automatic.promptTokens
      expect(explicit.generationTokens) == automatic.generationTokens
      expect(explicit.language) == "en"
      expect(
        try model.generate(
          audio: audio, generationParameters: STTGenerateParameters(language: "fr"))
      ).to(
        throwError { error in
          guard case WhisperError.invalidInput(let message) = error else {
            fail("Expected Whisper to reject a non-English language.")
            return
          }
          expect(message) == "Select a supported Whisper language code."
        })
    }
  }

  private static func verifyUpload(in directory: URL) async throws {
    let models = directory.appendingPathComponent("models", isDirectory: true)
    let model = models.appendingPathComponent(modelID, isDirectory: true)
    try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
    try writeCheckpoint(to: model)

    var wave = SpeechWave()
    let samples = (0..<frameCount).map { $0.isMultiple(of: 40) ? Float(0.25) : 0 }
    try samples.withUnsafeBufferPointer { try wave.append($0, sampleRate: 16_000) }
    let audio = try wave.encoded()
    try audio.write(
      to: directory.appendingPathComponent("upload.wav"), options: .withoutOverwriting)
    let index = ModelCatalog.Index(catalog: ModelCatalog(roots: [models.path]))
    let upload = try AudioTranscription.parse(
      contentType: "multipart/form-data; boundary=\(boundary)", body: multipart(audio)
    ) { requested, input in
      let descriptor = try XCTUnwrap(index.find(id: requested))
      return try WhisperCheckpoint(model: descriptor, roots: index.roots, input: input)
    }
    expect(upload.streaming) == true
    expect(upload.input.whisper?.modelID) == modelID
    expect(upload.input.whisper?.samples) == frameCount

    let received = AsyncStream<String>.makeStream()
    let reply = try await transcribeAudio(upload.input) { received.continuation.yield($0) }
    received.continuation.finish()
    var segments = [String]()
    for await segment in received.stream { segments.append(segment) }
    expect(segments) == [transcript]
    guard case .text(let actual) = reply else {
      fail("Expected the Whisper upload to return a text transcript.")
      return
    }
    expect(actual) == transcript
    try Data(transcript.utf8).write(
      to: directory.appendingPathComponent("expected-transcript.txt"), options: .withoutOverwriting)
  }

  private static func multipart(_ audio: Data) -> Data {
    var body = Data()
    for (field, value) in [("model", modelID), ("stream", "true")] {
      let header = "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(field)\"\r\n\r\n"
      body.append(contentsOf: (header + value + "\r\n").utf8)
    }
    let header =
      "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\";"
      + " filename=\"upload.wav\""
    body.append(contentsOf: (header + "\r\n\r\n").utf8)
    body.append(audio)
    body.append(contentsOf: "\r\n--\(boundary)--\r\n".utf8)
    return body
  }

  private static func writeCheckpoint(to directory: URL) throws {
    let config = WhisperConfig(
      vocabSize: 1_505,
      dModel: 8,
      encoderLayers: 1,
      encoderAttentionHeads: 1,
      encoderFfnDim: 16,
      decoderLayers: 1,
      decoderAttentionHeads: 1,
      decoderFfnDim: 16,
      bosTokenId: 0,
      eosTokenId: 0,
      padTokenId: 0,
      decoderStartTokenId: 2)
    try JSONEncoder().encode(config).write(to: directory.appendingPathComponent("config.json"))
    let generation = """
      {"decoder_start_token_id":2,"eos_token_id":0,"no_timestamps_token_id":3,
       "max_length":448,"suppress_tokens":[],"begin_suppress_tokens":[],"is_multilingual":false}
      """
    let settings = """
      {"tokenizer_class":"WhisperTokenizer",
       "added_tokens_decoder":{"0":{"content":"<|endoftext|>"},"2":{"content":"<|startoftranscript|>"},
       "3":{"content":"<|notimestamps|>"},"4":{"content":"<|0.00|>"},"1504":{"content":"<|30.00|>"}}}
      """
    let tokenizer = """
      {"model":{"type":"BPE","vocab":{"fixture":1},"merges":[]},
       "added_tokens":[{"id":0,"content":"<|endoftext|>","special":true},
       {"id":2,"content":"<|startoftranscript|>","special":true},
       {"id":3,"content":"<|notimestamps|>","special":true},
       {"id":4,"content":"<|0.00|>","special":true},{"id":1504,"content":"<|30.00|>","special":true}]}
      """
    for (name, contents) in [
      ("generation_config.json", generation), ("tokenizer_config.json", settings),
      ("tokenizer.json", tokenizer),
    ] {
      try Data(contents.utf8).write(to: directory.appendingPathComponent(name))
    }
    try writeWeights(config: config, to: directory)
  }

  private static func writeWeights(config: WhisperConfig, to directory: URL) throws {
    let model = WhisperModel(config: config)
    var weights = [String: MLXArray]()
    for (name, array) in model.parameters().flattened() {
      let shape: [Int]
      if name.hasPrefix("model.encoder.conv"), name.hasSuffix(".weight") {
        shape = [array.dim(0), array.dim(2), array.dim(1)]
      } else {
        shape = array.shape
      }
      weights[name] = MLXArray.zeros(shape)
    }
    // The tied embedding projects the first decoder position to "fixture" and the next to EOS.
    let width = config.dModel
    var tokens = [Float](repeating: 0, count: config.vocabSize * width)
    tokens[0] = -4
    tokens[1] = 4
    tokens[width] = 4
    tokens[width + 1] = -4
    var positions = [Float](repeating: 0, count: config.maxTargetPositions * width)
    positions[width] = 1
    positions[width + 1] = -1
    positions[2 * width] = -8
    positions[2 * width + 1] = 8
    weights["model.decoder.embed_tokens.weight"] = MLXArray(tokens, [config.vocabSize, width])
    weights["model.decoder.embed_positions.weight"] = MLXArray(
      positions, [config.maxTargetPositions, width])
    weights["model.decoder.layer_norm.weight"] = MLXArray.ones([width])
    try MLX.save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
  }

  private static func createDirectory(exportPath: String?) throws -> URL {
    let directory: URL
    if let exportPath {
      guard exportPath.hasPrefix("/") else {
        throw FixtureError.directory("Use an absolute Whisper fixture output path.")
      }
      directory = URL(fileURLWithPath: exportPath, isDirectory: true).standardizedFileURL
    } else {
      directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }
    guard !FileManager.default.fileExists(atPath: directory.path) else {
      throw FixtureError.directory("Select an unused Whisper fixture output directory.")
    }
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    return directory
  }

  private enum FixtureError: LocalizedError {
    case directory(String)

    var errorDescription: String? {
      switch self {
      case .directory(let message): return message
      }
    }
  }
}
