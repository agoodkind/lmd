//
//  Qwen3OmniLoadingTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLX
import MLXHuggingFace
import MLXInferenceCore
import MLXLMCommon
import MLXVLM
import Nimble
import Tokenizers
import XCTest

final class Qwen3OmniLoadingTests: XCTestCase {
  private let fixtures = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent()
    .deletingLastPathComponent()
    .appending(path: "Fixtures/inference")

  func testAudioDataMatchesTheSameAudioFile() async throws {
    let file = fixtures.appending(path: "inkling/sample.wav")
    let clip = UserInput.Audio.data(try Data(contentsOf: file), format: "wav")
    try await Device.withDefaultDevice(.cpu) {
      let context = try await VLMModelFactory.shared.load(
        from: fixtures.appending(path: "qwen3-omni/fixture/qwen3-omni"),
        using: #huggingFaceTokenizerLoader())
      var features = [[Float]]()
      for audio in [clip, .url(file)] {
        let input = UserInput(chat: [.user("ab", audios: [audio])])
        let prepared = try await context.processor.prepare(input: input)
        features.append(try XCTUnwrap(prepared.audio).features.asArray(Float.self))
      }
      expect(features[0]).toNot(beEmpty())
      expect(features[0]) == features[1]
    }
  }

  func testStandaloneProbeCanLoadAndPrepareTheLocalCheckpoint() async throws {
    let directory = fixtures.appending(path: "qwen3-omni/fixture/qwen3-omni")
    let configuration = ModelConfiguration(directory: directory)
    let architecture = try await ModelArchitectureProbe.inspect(configuration: configuration)
    expect(architecture.supportsVision) == true
    try await Device.withDefaultDevice(.cpu) {
      let context = try await VLMModelFactory.shared.load(
        from: directory, using: #huggingFaceTokenizerLoader())
      let input = try await context.processor.prepare(input: UserInput(prompt: "ab"))
      expect(input.text.tokens.size) == 2
    }
  }
}
