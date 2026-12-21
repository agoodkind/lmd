//
//  MiniMaxM3VLFixtureTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLX
import MLXNN
import XCTest

final class MiniMaxM3VLFixtureTests: XCTestCase {
  func testExportReducedMiniMaxBrokerFixture() throws {
    let environment = ProcessInfo.processInfo.environment
    guard
      let path = environment["LMD_MINIMAX_FIXTURE_DIR"]
        ?? environment["TEST_RUNNER_LMD_MINIMAX_FIXTURE_DIR"]
    else { throw XCTSkip("Set LMD_MINIMAX_FIXTURE_DIR to export the MiniMax broker fixture.") }
    guard path.hasPrefix("/") else {
      throw FixtureError.invalidExportDirectory
    }
    let directory = URL(fileURLWithPath: path, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let model = directory.appendingPathComponent("fixture/minimax-m3-vl", isDirectory: true)
    try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
    let tests = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent().deletingLastPathComponent()
    try Self.copyFiles(from: tests, to: directory, model: model)
    let data = try Data(contentsOf: model.appendingPathComponent("config.json"))
    let config = try JSONDecoder().decode(MiniMaxM3VLConfiguration.self, from: data)
    try Device.withDefaultDevice(.cpu) {
      try Self.writeWeights(config, to: model.appendingPathComponent("model.safetensors"))
    }
  }

  private static func copyFiles(from tests: URL, to directory: URL, model: URL) throws {
    let fixtures = tests.appendingPathComponent("Fixtures/MiniMaxM3VL", isDirectory: true)
    for name in ["config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"]
    {
      try FileManager.default.copyItem(
        at: fixtures.appendingPathComponent(name), to: model.appendingPathComponent(name))
    }
    try FileManager.default.copyItem(
      at: fixtures.appendingPathComponent("probe-red.json"),
      to: directory.appendingPathComponent("image-request.json"))
    try FileManager.default.copyItem(
      at: tests.deletingLastPathComponent().appendingPathComponent("red_32x32_2s.mp4"),
      to: directory.appendingPathComponent("red.mp4"))
  }

  private static func writeWeights(_ config: MiniMaxM3VLConfiguration, to file: URL) throws {
    let modelSeed: UInt64 = 23
    let patchSeed: UInt64 = 24
    let model = withRandomState(.init(seed: modelSeed)) { MiniMaxM3VL(config) }
    var tensors = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    let patch = "vision_tower.vision_model.embeddings.patch_embedding.weight"
    let patchShape = try XCTUnwrap(tensors[patch]).shape
    tensors[patch] = withRandomState(.init(seed: patchSeed)) { MLXRandom.normal(patchShape) }
    let projection = "language_model.lm_head.weight"
    let head = try XCTUnwrap(tensors[projection])
    let vocabularySize = 64
    let width = 16
    guard head.shape == [vocabularySize, width] else {
      throw FixtureError.invalidOutputShape
    }
    // Keep greedy output within the fixture tokenizer's letter tokens.
    let letters = head[6..<29, 0...]
    tensors[projection] = concatenated([
      MLXArray.zeros([6, width]), letters, .zeros([3, width]), -letters, .zeros([9, width]),
    ])
    try MLX.save(arrays: tensors, metadata: ["format": "mlx"], url: file)
  }

  private enum FixtureError: Error, LocalizedError {
    case invalidExportDirectory
    case invalidOutputShape

    var errorDescription: String? {
      switch self {
      case .invalidExportDirectory: "Set LMD_MINIMAX_FIXTURE_DIR to a new absolute directory."
      case .invalidOutputShape: "The MiniMax fixture needs 64 vocabulary rows and 16 features."
      }
    }
  }
}
