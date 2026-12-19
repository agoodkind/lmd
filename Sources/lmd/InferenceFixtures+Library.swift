//
//  InferenceFixtures+Library.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceFixtureLibrary")

extension InferenceFixtures {
  struct Export {
    let key: String
    let folder: String
    let test: String

    init(_ key: String, _ folder: String, _ test: String) {
      self.key = key
      self.folder = folder
      self.test = test
    }
  }

}

// MARK: - InferenceFixtures.ExportPlan

extension InferenceFixtures.ExportPlan {
  private typealias Export = InferenceFixtures.Export

  func library() throws {
    var exports: [Export] = []
    if suites.contains("media") {
      exports += [
        Export("D1_OMNI", "omni", "D1OmniTests/exportBrokerFixture()"),
        Export("OCR2", "ocr2", "DeepseekOCR2VisionTests/testExportBrokerFixture"),
        Export(
          "UNLIMITED_OCR",
          "unlimited-crops",
          "DeepseekOCRTests/testExportUnlimitedOCRBaseBrokerFixture"),
        Export(
          "GLM45V", "glm45", "Glm4VMoECheckpointTests/testUnfusedImageAndTextCheckpointRoundTrip"),
      ]
    }
    if suites.contains("embeddings") {
      exports += [
        Export("COLQWEN25", "colqwen25", "ColQwen25EmbeddingTests/exportBrokerFixture()"),
        Export("GEMMA2", "gemma2", "EmbeddingGemma2Tests/exportBrokerMediaFixture()"),
        Export("SIGLIP2", "siglip2", "Siglip2ImageEmbeddingTests/exportBrokerFixture()"),
        Export(
          "FIXED_SIGLIP", "siglip-fixed", "Siglip2ImageEmbeddingTests/exportFixedBrokerFixture()"),
      ]
    }
    if !suites.isDisjoint(with: ["media", "embeddings"]) {
      exports.append(
        Export(
          "QWEN3_VL_EMBED", "qwen3-vl", "Qwen3VLContinuationTests/testExportEmbeddingBrokerFixture")
      )
    }
    if suites.contains("mtp") {
      exports.append(
        Export("GGUF_MTP", "gguf-mtp", "GGUFQwen35MTPTests/testExportStreamedMTPTargetForBroker"))
    }
    if suites.contains("experts") {
      exports.append(
        Export(
          "QWEN35_EXPERT",
          "qwen35-experts",
          "Qwen4ExpertStreamingTests/testExportQwen35ExpertStreamingBrokerFixture"))
    }
    guard !exports.isEmpty else { return }
    try xcode(
      "mlx-swift-lm",
      scheme: "mlx-swift-lm-Package",
      package: serverDirectory.appending(path: "mlx-swift-lm"),
      exports: exports)
  }

  func audio() throws {
    guard suites.contains("speech") else { return }
    let package = root.appending(path: "Products/Patched/mlx-audio-swift")
    try xcode(
      "speech",
      scheme: "MLXAudio-Package",
      package: package,
      exports: [
        Export("KOKORO", "kokoro", "KokoroLocalTests/KokoroLocalTests"),
        Export("GRANITE_CTC", "granite", "GraniteCTCLocalTests/GraniteCTCLocalTests"),
      ])
    try xcode(
      "kitten",
      scheme: "MLXAudio-Package",
      package: package,
      exports: [Export("KITTEN_TTS", "kitten", "KittenLocalTests/KittenLocalTests")])
  }

  private func xcode(_ label: String, scheme: String, package: URL, exports: [Export]) throws {
    let derived = work.appending(path: "Derived").appending(path: scheme)
    var arguments = [
      "xcodebuild", "test", "-skipPackagePluginValidation", "-scheme", scheme,
      "-destination", "platform=macOS,arch=arm64", "-derivedDataPath", derived.path,
      "-parallel-testing-enabled", "NO",
    ]
    var environment: [String: String] = [:]
    for export in exports {
      let prefix = scheme == "MLXAudio-Package" ? "" : "MLXLMTests/"
      arguments.append("-only-testing:\(prefix)\(export.test)")
      environment["TEST_RUNNER_LMD_\(export.key)_FIXTURE_DIR"] = path(export.folder)
    }
    if label == "kitten" {
      environment["TEST_RUNNER_LMD_KITTEN_TTS_PRONUNCIATION_DIR"] = path("kokoro/kokoro/g2p")
    }
    try run(label, arguments, at: package, exports: environment)
    for export in exports { try check(export.folder) }
    log.info("fixtures.library_exported name=\(label, privacy: .public)")
  }
}
