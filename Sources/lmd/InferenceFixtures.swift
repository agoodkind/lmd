//
//  InferenceFixtures.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceFixtures")

enum InferenceFixtures {
  static func generate(root: URL, work: URL, configuration: String, suites: Set<String>) throws
    -> URL
  {
    let fixtures = work.appending(path: "fixtures")
    try FileManager.default.createDirectory(at: fixtures, withIntermediateDirectories: false)
    let plan = ExportPlan(root: root, work: work, fixtures: fixtures, suites: suites)
    log.notice("fixtures.generating count=\(suites.count, privacy: .public)")
    try plan.copyReferences()
    try plan.application(configuration: configuration)
    try plan.library()
    try plan.audio()
    try plan.server()
    try plan.normalize()
    log.notice("fixtures.generated path=\(fixtures.path, privacy: .public)")
    return fixtures
  }

  struct ExportPlan {
    let root: URL
    let work: URL
    let fixtures: URL
    let suites: Set<String>

    var serverDirectory: URL { root.appending(path: "Products/Patched/SwiftLM") }

    func copyReferences() throws {
      log.debug("fixtures.copying_references path=\(fixtures.path, privacy: .public)")
      let inputs = root.appending(path: "Tests/Fixtures/inference")
      var names = Set<String>()
      if suites.contains("architectures") {
        names.formUnion(["kimi", "inkling", "inkling-packed", "v41"])
      }
      if !suites.isDisjoint(with: ["architectures", "media"]) { names.insert("qwen3-omni") }
      if suites.contains("architectures") {
        try FileManager.default.copyItem(
          at: root.appending(path: "red_32x32_2s.mp4"),
          to: fixtures.appending(path: "red_32x32_2s.mp4"))
      }
      if !suites.isDisjoint(with: ["lifecycle", "draft"]) { names.insert("dense") }
      if !suites.isDisjoint(with: ["lifecycle", "media"]) {
        names.formUnion(["video", "long-video"])
      }
      if suites.contains("lifecycle") { names.insert("utf17") }
      if suites.contains("cluster") { names.insert("cluster") }
      if suites.contains("speech") { names.insert("speech") }
      for name in names.sorted() {
        try FileManager.default.copyItem(
          at: inputs.appending(path: name), to: fixtures.appending(path: name))
      }
    }

    func application(configuration: String) throws {
      var exports: [String: String] = [:]
      var tests: [String] = []
      if !suites.isDisjoint(with: ["lifecycle", "embeddings"]) {
        exports["LMD_QWEN2_CODE_FIXTURE_DIR"] = path("qwen2-code")
        tests.append("Qwen2CodeEmbeddingTests")
      }
      if suites.contains("embeddings") {
        exports["LMD_LFM2_FIXTURE_DIR"] = path("lfm2")
        tests += [
          "LFM2BrokerFixtureTests", "testCancelledPackedForwardThrowsBeforeEvaluatingSubBatches",
        ]
      }
      if suites.contains("speech") {
        exports["LMD_WHISPER_FIXTURE_DIR"] = path("whisper")
        tests.append("WhisperFixtureTests")
      }
      if suites.contains("lifecycle") {
        exports["LMD_MINIMAX_FIXTURE_DIR"] = path("minimax")
        tests.append("MiniMaxM3VLFixtureTests")
        exports["LMD_QWEN35_VIDEO_SMOKE_FIXTURE_DIR"] = path("video")
        tests += ["Qwen35VideoSmokeTests", "testMeasuredPeakControlsMatchingReloadAdmission"]
      }
      guard !tests.isEmpty else { return }
      exports["LMD_TEST_FILTER"] = tests.joined(separator: "|")
      try run(
        "application", ["make", "test", "CONFIG=\(configuration)"], at: root, exports: exports)
    }

    func server() throws {
      var exports: [String: String] = [:]
      if suites.contains("draft") {
        exports = [
          "INKLING_DFLASH2": "inkling-draft", "QWEN36_MOE_DFLASH2": "qwen36",
          "FLINT_DFLASH2": "flint", "FLASH_NEXT_DFLASH2": "flash-next",
          "ORNITH_SIDECAR": "ornith", "QWEN38_EXPLICIT_DFLASH2": "qwen38",
        ]
      }
      if !suites.isDisjoint(with: ["draft", "experts"]) { exports["QWEN4_AUTO_DFLASH2"] = "qwen4" }
      if !suites.isDisjoint(with: ["mtp", "experts"]) { exports["STREAMED_MTP"] = "mtp-experts" }
      if suites.contains("mtp") { exports["NATIVE_MTP_RESTART"] = "native-mtp" }
      if suites.contains("lifecycle") { exports["COREML_SPLIT_BROKER"] = "coreml" }
      if suites.contains("media") {
        exports["D1_LFM3_OMNI"] = "omni-lfm3"
        exports["BATCH_VISION"] = "batch-vision"
      }
      guard !exports.isEmpty else { return }
      var environment: [String: String] = [:]
      for (key, folder) in exports {
        environment["LMD_\(key)_FIXTURE_DIR"] = path(folder)
      }
      if suites.contains("media") {
        environment["LMD_BATCH_VISION_MEDIA_DIR"] = path("qwen3-vl/Qwen3-VL-Embedding-Fixture")
      }
      try run(
        "swiftlm",
        ["make", "test-filter", "FILTER=\(serverTests().joined(separator: "|"))"],
        at: serverDirectory,
        exports: environment)
      for folder in exports.values { try check(folder) }
    }

    private func serverTests() -> [String] {
      var selectors = ["testExport"]
      if suites.contains("draft") {
        selectors += [
          "testNativeDraftRollsBackAgainstAffineAndTurboTargets", "FlintDFlashTests",
          "DFlashVerificationDepthTests", "SpecPrefillServingTests",
          "testSampledQwen4AcceptanceAndRollbackMatchDirectDecoding",
          "testTurboWidthsPreserveContinuationAcrossMemoryAndDiskRestores",
          "testINT8DiskRestoreRejectsCorruptionBeforeUpdatingAnyLayer",
        ]
      }
      if suites.contains("experts") {
        selectors.append("testStreamedDFlash2ReadFailureStopsBothRowsBeforeOutput")
      }
      if suites.contains("mtp") { selectors.append("NativeMTPTests") }
      if suites.contains("lifecycle") {
        selectors += ["CoreMLExportTests", "BatchAdmissionPromotionTests"]
      }
      return selectors
    }

    func path(_ folder: String) -> String { fixtures.appending(path: folder).path }

    func check(_ folder: String) throws {
      let directory = fixtures.appending(path: folder)
      let contents = try FileManager.default.subpathsOfDirectory(atPath: directory.path)
      let weights = contents.filter { $0.hasSuffix(".safetensors") || $0.hasSuffix(".gguf") }
      guard !weights.isEmpty else {
        throw InferenceFailure("The \(folder) exporter did not produce checkpoint weights.")
      }
      for weight in weights {
        let details = try directory.appending(path: weight).resourceValues(
          forKeys: [.isRegularFileKey, .fileSizeKey])
        guard details.isRegularFile == true, let size = details.fileSize, size > 0 else {
          throw InferenceFailure("The \(folder) exporter produced invalid weights at \(weight).")
        }
      }
    }

    func run(_ name: String, _ arguments: [String], at directory: URL, exports: [String: String])
      throws
    {
      log.notice("fixtures.export_started exporter=\(name, privacy: .public)")
      _ = try InferenceProcess.run(
        URL(fileURLWithPath: "/usr/bin/env"),
        arguments,
        directory: directory,
        environment: exports,
        output: work.appending(path: "export-\(name).log"))
    }
  }
}
