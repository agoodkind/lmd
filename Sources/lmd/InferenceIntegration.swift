//
//  InferenceIntegration.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceIntegration")

enum InferenceIntegration {
  static func lifecycle(context: InferenceContext, broker: InferenceBroker) throws {
    let environment = [
      "LMD_XPC_USE_LAUNCHD_DAEMON": "1",
      "LMD_INTEGRATION": "1",
      "LMD_TEST_BASE_URL": context.endpoint.absoluteString,
      "LMD_CONTROL_SERVICE": broker.controlService,
      "LMD_TEST_HUB_SERVICE": broker.controlService,
      "LMD_TEST_HUB_HOME": broker.home.path,
      "LMD_TEST_BATCH_MODEL": "fixture/utf17",
      "LMD_TEST_DENSE_MODEL": "fixture/dense",
      "LMD_TEST_EMBED_MODEL": "fixture/qwen2-code-embedding",
      "LMD_MINIMAX_FIXTURE_DIR": context.fixtures.appendingPathComponent("minimax").path,
      "LMD_BINARY_DIR": broker.products.path,
      "LMD_SWIFTLM_BINARY": broker.products.appendingPathComponent("swiftlm/SwiftLM").path,
    ]
    try test(
      Self.denseCase,
      context: context,
      broker: broker,
      environment: environment,
      expected: [Self.denseCase])
    let filter = "IntegrationTests.*(\(Self.lifecycleCases.joined(separator: "|")))"
    try test(
      filter,
      context: context,
      broker: broker,
      environment: environment,
      expected: Self.lifecycleCases)
  }

  private static let denseCase = "testReleaseAndAliasReloadKeepDenseModelConfigurationAndDiskCache"

  private static let lifecycleCases = [
    "testReadinessStatusAndInvalidReleaseRequests",
    "testRepeatedParallelBatchesFinishEveryRequest",
    "testSelectedGGUFCreatesOneCatalogEntry",
    "testRepeatedInvalidPDFsReleaseTheRenderer",
    "testSandboxedPDFPagesInChatMessagesAndResponses",
    "testEmbeddingsBatchAgainstRunningBroker",
    "testModelLookupAgainstRunningBroker",
    "testTwoListenersCoexistUnderOneLaunchdJob",
    "testBrokerHealthLoadedPreloadEmbedUnload",
    "testReducedMiniMaxAcceptsImagesAndVideoAndRejectsAudio",
  ]

  static func test(
    _ filter: String,
    context: InferenceContext,
    broker: InferenceBroker,
    environment: [String: String],
    expected: [String] = []
  ) throws {
    var settings = environment
    settings["LMD_TEST_FILTER"] = filter
    let label = expected == [Self.denseCase] ? "integration-dense" : "integration-lifecycle"
    let result = expected.isEmpty ? "integration-worker" : label
    let output = context.evidence.appendingPathComponent("\(result)-tests.log")
    log.debug("inference.integration_started filter=\(filter, privacy: .public)")
    let data = try InferenceProcess.run(
      URL(fileURLWithPath: "/usr/bin/make"),
      ["test", "CONFIG=\(broker.products.lastPathComponent)"],
      directory: broker.root,
      environment: settings,
      output: output)
    guard let summary = String(bytes: data, encoding: .utf8) else {
      throw InferenceFailure("Cannot decode the integration output at \(output.path).")
    }
    let entries = summary.split(separator: "\n").filter { $0.contains("IntegrationTests.") }
    let passed = entries.filter { $0.contains(" passed ") }
    let cases = expected.isEmpty ? [filter] : expected
    guard cases.allSatisfy({ name in passed.contains { $0.contains(" \(name)]") } }),
      !entries.contains(where: { $0.contains(" skipped ") })
    else {
      throw InferenceFailure("An isolated integration test did not execute. See \(output.path).")
    }
  }
}
