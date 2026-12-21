//
//  KokoroCheckpointTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import LMDServeSupport

final class KokoroCheckpointTests: XCTestCase {
  private let metadata = """
    {"model_type":"kokoro","hidden_dim":512,
     "plbert":{"num_hidden_layers":12,"num_attention_heads":12,"max_position_embeddings":512},
     "istftnet":{"upsample_initial_channel":512,"upsample_rates":[10,6],"gen_istft_hop_size":5}}
    """

  func testLocalModelPreservesVoiceAndProducesBoundedHostRequest() throws {
    let (root, model) = try fixture()
    let speech = try request(voice: "af_test")
    let checkpoint = try KokoroCheckpoint(model: model, roots: [root.path], speech: speech)
    expect(checkpoint.request.input) == "A short prompt."
    expect(checkpoint.request.speed) == 1
    expect(checkpoint.request.voice) == "af_test"
    expect(checkpoint.request.language) == "en-US"
    expect(checkpoint.request.maximumFrames) == 1_200
    expect(checkpoint.reservation) > model.sizeBytes
    let voices = try KokoroCheckpoint.voices(for: model, roots: [root.path])
    expect(voices.map(\.id)) == ["af_test"]
    let data = try PropertyListEncoder().encode(
      MediaRecognition.Request.synthesis(checkpoint.request))
    guard
      case .synthesis(let decoded) = try PropertyListDecoder().decode(
        MediaRecognition.Request.self, from: data)
    else {
      fail("Expected a synthesis request.")
      return
    }
    expect(decoded.resources) == checkpoint.request.resources
    expect(decoded.maximumFrames) == checkpoint.request.maximumFrames
  }

  func testRejectsVoiceTraversalAndOverlongWords() throws {
    let (root, model) = try fixture()
    for speech in [
      try request(voice: "af_../test"),
      try request(voice: "af_test", input: String(repeating: "a", count: 64)),
    ] {
      expect(try KokoroCheckpoint(model: model, roots: [root.path], speech: speech)).to(
        throwError())
    }
  }

  func testReservationAccountsForWaveformFramesAndPackedWeights() throws {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let config = try decoder.decode(KokoroCheckpoint.Metadata.self, from: Data(metadata.utf8))
    let packedText = metadata.replacingOccurrences(
      of: "{\"model_type", with: "{\"quantization\":{\"bits\":4},\"model_type")
    let packed = try decoder.decode(KokoroCheckpoint.Metadata.self, from: Data(packedText.utf8))
    func estimate(_ metadata: KokoroCheckpoint.Metadata, frames: Int) throws -> Int64 {
      try KokoroCheckpoint.reservation(
        metadata: metadata, weightBytes: 1_000_000, pronunciationBytes: 100_000, frames: frames)
    }
    let short = try estimate(config, frames: 100)
    let extended = try estimate(config, frames: 200)
    expect(extended) > short
    expect(try estimate(packed, frames: 100)) > short
    expect(try estimate(config, frames: 1_201)).to(throwError())
  }

  func testRejectsOversizedLocalAssetsBeforeStartingTheHost() throws {
    let (root, model) = try fixture()
    let voiceFile = URL(fileURLWithPath: model.path)
      .appendingPathComponent("voices/af_test.safetensors")
    let writer = try FileHandle(forWritingTo: voiceFile)
    try writer.truncate(atOffset: 1_048_577)
    try writer.close()
    let speech = try request(voice: "af_test")
    expect(try KokoroCheckpoint(model: model, roots: [root.path], speech: speech)).to(throwError())
  }

  private func request(voice: String, input: String = "A short prompt.") throws -> AudioSpeech {
    let data = try JSONEncoder().encode(["model": "local-kokoro", "voice": voice, "input": input])
    return try AudioSpeech(body: data, acceptsLocalModels: true)
  }

  private func fixture() throws -> (URL, ModelDescriptor) {
    let files = FileManager.default
    let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let directory = root.appendingPathComponent("local-kokoro")
    let g2p = directory.appendingPathComponent("g2p")
    let voices = directory.appendingPathComponent("voices")
    try files.createDirectory(at: g2p, withIntermediateDirectories: true)
    try files.createDirectory(at: voices, withIntermediateDirectories: false)
    addTeardownBlock { try files.removeItem(at: root) }
    try Data(metadata.utf8).write(to: directory.appendingPathComponent("config.json"))
    try Data([1]).write(to: directory.appendingPathComponent("model.safetensors"))
    try Data([1]).write(to: voices.appendingPathComponent("af_test.safetensors"))
    try Data([1]).write(to: voices.appendingPathComponent("jf_unused.safetensors"))
    let config =
      #"{"max_position_embeddings":64,"d_model":128,"encoder_layers":1,"decoder_layers":1}"#
    try Data(config.utf8).write(to: g2p.appendingPathComponent("us_bart_config.json"))
    for name in ["us_bart.safetensors", "us_gold.json", "us_silver.json"] {
      try Data([1]).write(to: g2p.appendingPathComponent(name))
    }
    let model = ModelDescriptor(
      id: "local-kokoro", displayName: "Kokoro", path: directory.path, sizeBytes: 1)
    return (root, model)
  }
}
