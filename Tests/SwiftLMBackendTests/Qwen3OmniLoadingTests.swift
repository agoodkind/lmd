//
//  Qwen3OmniLoadingTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXHuggingFace
import MLXInferenceCore
import MLXLMCommon
import MLXVLM
import Nimble
import Tokenizers
import XCTest

final class Qwen3OmniLoadingTests: XCTestCase {
  func testStandaloneProbeCanLoadAndPrepareTheLocalCheckpoint() async throws {
    let directory = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appending(path: "Fixtures/inference/qwen3-omni/fixture/qwen3-omni")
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
