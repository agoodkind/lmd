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
    guard !exports.isEmpty || suites.contains("architectures") else { return }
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
  }

  func kitten() throws {
    let package = root.appending(path: "Products/Patched/mlx-audio-swift")
    let pronunciation = fixtures.appending(path: "kokoro/kokoro/g2p")
    let assets = ["us_gold.json", "us_silver.json", "us_bart_config.json", "us_bart.safetensors"]
    for asset in assets { try requireNonemptyFile(pronunciation.appending(component: asset)) }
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
    if label == "mlx-swift-lm", suites.contains("media") {
      let selectors = [
        "DeepseekOCRTests/testOCRDecoderRetainsImagePromptAndSlidesGeneratedTokens",
        "DeepseekOCRTests/testFactoryRejectsUnlimitedOCRWindowInDeepSeekOCRMetadata",
        "DeepseekOCR2VisionTests/testFactoryRejectsUnlimitedOCRWindowInDeepSeekOCR2Metadata",
      ]
      arguments += selectors.map { "-only-testing:MLXLMTests/\($0)" }
    }
    if label == "mlx-swift-lm", suites.contains("experts") {
      arguments.append(
        "-only-testing:MLXLMTests/Qwen4ExpertStreamingTests/testQwen35MixedShardsRecoverAfterCancelledPrefill"
      )
    }
    if label == "mlx-swift-lm", suites.contains("architectures") {
      arguments += [
        "-only-testing:MLXLMTests/KimiK3DeltaTests",
        "-only-testing:MLXLMTests/KimiK31IndexerTests",
      ]
    }
    if label == "kitten" {
      environment["TEST_RUNNER_LMD_KITTEN_TTS_PRONUNCIATION_DIR"] = path("kokoro/kokoro/g2p")
    }
    let isolated = try isolatedPackage(package)
    try run(label, arguments, at: isolated, exports: environment)
    let requestExports: Set<String> = [
      "omni", "ocr2", "unlimited-crops", "gemma2", "siglip2",
      "siglip-fixed", "qwen3-vl", "kokoro", "kitten",
    ]
    for export in exports {
      try check(export.folder, requiresRequest: requestExports.contains(export.folder))
    }
    log.info("fixtures.library_exported name=\(label, privacy: .public)")
  }

  private func isolatedPackage(_ package: URL) throws -> URL {
    // Other development commands can generate an Xcode project beside Package.swift.
    let fileManager = FileManager.default
    let packages = work.appending(path: "Products/Patched")
    let gguf = work.appending(path: "Packages/LMDGGUF")
    if !fileManager.fileExists(atPath: gguf.path) {
      try fileManager.createDirectory(
        at: gguf.deletingLastPathComponent(), withIntermediateDirectories: true)
      try fileManager.createSymbolicLink(
        at: gguf, withDestinationURL: root.appending(path: "Packages/LMDGGUF"))
    }
    let source = serverDirectory.appending(path: "mlx-swift")
    let dependency = packages.appending(path: "SwiftLM/mlx-swift")
    try fileManager.createDirectory(
      at: dependency.deletingLastPathComponent(), withIntermediateDirectories: true)
    if !fileManager.fileExists(atPath: dependency.path) {
      try fileManager.createSymbolicLink(at: dependency, withDestinationURL: source)
    }
    let parent =
      package.lastPathComponent == "mlx-swift-lm"
      ? dependency.deletingLastPathComponent() : packages
    let target = parent.appending(path: package.lastPathComponent)
    if fileManager.fileExists(atPath: target.path) { return target }
    let staging = parent.appending(component: "\(package.lastPathComponent).\(UUID().uuidString)")
    try fileManager.createDirectory(at: staging, withIntermediateDirectories: false)
    log.debug("fixtures.package_staged path=\(target.path, privacy: .public)")
    for item in try fileManager.contentsOfDirectory(
      at: package, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
    where item.pathExtension != "xcodeproj" && item.pathExtension != "xcworkspace" {
      try fileManager.copyItem(at: item, to: staging.appending(component: item.lastPathComponent))
    }
    try fileManager.moveItem(at: staging, to: target)
    return target
  }
}
