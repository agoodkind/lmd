//
//  RegistryComparisonTests.swift
//  LMDDevTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import lmd_dev

final class RegistryComparisonTests: XCTestCase {
  func testChangesKeepSharedFactoryAliasesAndReportRemovedModels() throws {
    let tool = try DevTool()
    let fixture = tool.repoRoot.appending(path: "Tests/Fixtures/inference/registry.json")
    var report = try JSONDecoder().decode(RegistryComparison.self, from: Data(contentsOf: fixture))
    let paths = report.registrySources
    let language = Data(
      """
      ModelTypeRegistry<Text> = .init(
          creators: [
              "mimo_v2_flash": makeMiMo,
              "cohere2_moe": makeCohere,
              "mimo_v2": makeMiMo,
              "mimo_v2": makeMiMo,
          ],
          pipeliners: [
              "pipeline_only": makePipeline,
          ])
      """.utf8)
    let vision = Data(
      """
      ModelTypeRegistry<Vision> = makeRegistry([
          "llava": create,
          ])
      """.utf8)
    let embedding = Data(
      """
      ModelTypeRegistry<Embedding> = .init(creators: [
          "bert": create,
          ])
      """.utf8)
    let sources = [
      try XCTUnwrap(paths["text"]): language,
      try XCTUnwrap(paths["vision"]): vision,
      try XCTUnwrap(paths["embedding"]): embedding,
    ]
    try report.compare(
      root: tool.repoRoot,
      revision: "test-revision",
      read: { try XCTUnwrap(sources[$0]) },
      digest: tool.sha256Hex(of:))
    expect(report.registered["text"]) == ["cohere2_moe", "mimo_v2", "mimo_v2_flash"]
    expect(report.registered["embedding"]) == ["bert"]
    expect(report.addedFactoryKeys?["text"]) == ["cohere2_moe"]
    expect(report.removedFactoryKeys?["vision"]).to(contain("qwen3_omni_moe"))
    expect(report.addedFactoryKeys?["vision"]) == ["llava"]
    expect(report.unmatchedVision).toNot(contain("llava"))
    expect(report.unmatchedText).toNot(contain("cohere2_moe"))
    expect(report.registrySha256["text"]) == tool.sha256Hex(of: language)
    expect(report.commit) == "test-revision"
    expect {
      try report.compare(
        root: tool.repoRoot, revision: "broken", read: { _ in Data() }, digest: tool.sha256Hex(of:))
    }.to(throwError())
  }
}
