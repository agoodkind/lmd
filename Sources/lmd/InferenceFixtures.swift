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
  static func generate(
    root: URL, work: URL, configuration: String, suites: Set<String>
  ) async throws -> (URL, InferenceChecks) {
    let fixtures = work.appending(path: "fixtures")
    try FileManager.default.createDirectory(at: fixtures, withIntermediateDirectories: false)
    let plan = ExportPlan(root: root, work: work, fixtures: fixtures, suites: suites)
    log.notice("fixtures.generating count=\(suites.count, privacy: .public)")
    var checks = InferenceChecks()
    try await checks.attempt("copy-references") { try plan.copyReferences() }
    try await checks.attempt("application") { try plan.application(configuration: configuration) }
    try await checks.attempt("library") { try plan.library() }
    try await checks.attempt("audio") { try plan.audio() }
    if suites.contains("speech") {
      try await checks.attempt("kitten") { try plan.kitten() }
    }
    try await checks.attempt("server") { try plan.server() }
    try await checks.attempt("normalize") { try await plan.normalize() }
    log.notice("fixtures.attempted path=\(fixtures.path, privacy: .public)")
    return (fixtures, checks)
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
      if !suites.isDisjoint(with: ["lifecycle", "draft"]) { names.insert("dense") }
      if !suites.isDisjoint(with: ["lifecycle", "media"]) {
        names.formUnion(["video", "long-video"])
      }
      if suites.contains("lifecycle") { names.insert("utf17") }
      if suites.contains("cluster") { names.insert("cluster") }
      if suites.contains("speech") { names.insert("speech") }
      var sources = names.sorted().map { inputs.appending(path: $0) }
      if suites.contains("architectures") {
        sources.append(root.appending(path: "red_32x32_2s.mp4"))
      }
      try copyInputs(sources)
    }

    private func copyInputs(_ sources: [URL]) throws {
      log.debug("fixtures.copying_inputs count=\(sources.count, privacy: .public)")
      var failures: [String] = []
      for source in sources {
        try Task.checkCancellation()
        do {
          try FileManager.default.copyItem(
            at: source, to: fixtures.appending(component: source.lastPathComponent))
        } catch {
          log.error(
            "fixtures.copy_failed source=\(source.path, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
          )
          failures.append("\(source.lastPathComponent). \(error.localizedDescription)")
        }
      }
      guard failures.isEmpty else { throw InferenceFailure(failures.joined(separator: "\n")) }
    }

    func application(configuration: String) throws {
      var exports: [String: String] = [:]
      var tests: [String] = []
      if !suites.isDisjoint(with: ["lifecycle", "embeddings"]) {
        exports["LMD_QWEN2_CODE_FIXTURE_DIR"] = path("qwen2-code")
        tests.append("Qwen2CodeEmbeddingTests")
      }
      if suites.contains("embeddings") {
        exports["LMD_COLQWEN25_FIXTURE_DIR"] = path("colqwen25")
        tests.append("ColQwen25EmbeddingTests")
        exports["LMD_SIGLIP2_FIXTURE_DIR"] = path("siglip2")
        exports["LMD_FIXED_SIGLIP_FIXTURE_DIR"] = path("siglip-fixed")
        tests.append("Siglip2ImageEmbeddingTests")
        exports["LMD_LFM2_FIXTURE_DIR"] = path("lfm2")
        tests += [
          "LFM2BrokerFixtureTests", "testCancelledPackedForwardThrowsBeforeEvaluatingSubBatches",
        ]
      }
      if suites.contains("mtp") {
        exports["LMD_GGUF_MTP_FIXTURE_DIR"] = path("gguf-mtp")
        tests.append("GGUFQwen35MTPTests")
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
      if suites.contains("media") {
        exports["LMD_OCR2_FIXTURE_DIR"] = path("ocr2")
        exports["LMD_UNLIMITED_OCR_FIXTURE_DIR"] = path("unlimited-crops")
        exports["LMD_GLM45V_FIXTURE_DIR"] = path("glm45")
        tests += ["DeepseekOCRTests", "DeepseekOCR2VisionTests", "Glm4VMoECheckpointTests"]
      }
      guard !tests.isEmpty else { return }
      exports["LMD_TEST_FILTER"] = tests.joined(separator: "|")
      try run(
        "application", ["make", "test", "CONFIG=\(configuration)"], at: root, exports: exports)
      if suites.contains("media") {
        try check("glm45", requiredRequests: ["image-request.json", "text-request.json"])
        try check("ocr2", requiredRequests: ["global-request.json", "local-request.json"])
        try check(
          "unlimited-crops", requiredRequests: ["base-chat-request.json", "crop-chat-request.json"])
      }
      if suites.contains("mtp") {
        try check("gguf-mtp", requiredRequests: ["reference.json"])
      }
      if suites.contains("embeddings") {
        try check("colqwen25", requiresRequest: true)
        try check("siglip2", requiresRequest: true)
        try check("siglip-fixed", requiresRequest: true)
      }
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
      let chatExports: Set<String> = [
        "INKLING_DFLASH2", "QWEN36_MOE_DFLASH2", "FLINT_DFLASH2", "FLASH_NEXT_DFLASH2",
        "ORNITH_SIDECAR", "NATIVE_MTP_RESTART", "COREML_SPLIT_BROKER",
      ]
      for (key, folder) in exports.sorted(by: { $0.key < $1.key }) {
        let required = chatExports.contains(key) ? ["chat-request.json"] : []
        try check(folder, requiredRequests: required)
      }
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

    func check(
      _ folder: String, requiredRequests: [String] = [], requiresRequest: Bool = false
    ) throws {
      let directory = fixtures.appending(path: folder)
      let contents = try FileManager.default.subpathsOfDirectory(atPath: directory.path)
      let weights = contents.filter { $0.hasSuffix(".safetensors") || $0.hasSuffix(".gguf") }
      guard !weights.isEmpty else {
        throw InferenceFailure("The \(folder) exporter did not produce checkpoint weights.")
      }
      for weight in weights {
        try requireNonemptyFile(directory.appending(path: weight))
      }
      let requests = contents.filter { $0.hasSuffix("-request.json") }
      if requiresRequest, !requests.contains(where: { !$0.contains("/") }) {
        throw InferenceFailure("The \(folder) exporter did not produce a request.")
      }
      for request in Set(requests + requiredRequests).sorted() {
        let file = directory.appending(path: request)
        try requireNonemptyFile(file)
        do {
          _ = try JSONSerialization.jsonObject(
            with: Data(contentsOf: file), options: .fragmentsAllowed)
        } catch {
          throw InferenceFailure(
            "Cannot parse the fixture request at \(file.path). \(error.localizedDescription)")
        }
      }
    }

    func requireNonemptyFile(_ file: URL) throws {
      let details = try file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      guard details.isRegularFile == true, let size = details.fileSize, size > 0 else {
        throw InferenceFailure("Expected a nonempty regular fixture file at \(file.path).")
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
