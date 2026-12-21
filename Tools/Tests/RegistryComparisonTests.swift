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
  func testChangesKeepSharedFactoryAliasesAndSeparateAdmissionKeys() throws {
    let tool = try DevTool()
    let fixture = tool.repoRoot.appending(path: "Tests/Fixtures/inference/registry.json")
    var report = try JSONDecoder().decode(RegistryComparison.self, from: Data(contentsOf: fixture))
    let paths = report.registrySources
    let admission = Data(#"public static let modelType = "new_omni""#.utf8)
    let language = Data(
      """
      ModelTypeRegistry<Text> = .init(creators: [
          "mimo_v2_flash": makeMiMo,
          "cohere2_moe": makeCohere,
          "mimo_v2": makeMiMo,
          "mimo_v2": makeMiMo,
          ])
      """.utf8)
    let vision = Data(
      """
      ModelTypeRegistry<Vision> = makeRegistry([
          Qwen3OmniChatAdmission.modelType: Qwen3OmniChatAdmission.makeModel,
          "llava": create,
          ])
      """.utf8)
    let sources = [
      try XCTUnwrap(paths["text"]): language,
      try XCTUnwrap(paths["vision"]): vision,
      try XCTUnwrap(paths["embedding"]): language,
      "Libraries/MLXVLM/Models/Qwen3OmniChatFactory.swift": admission,
    ]
    try report.compare(
      root: tool.repoRoot,
      revision: "test-revision",
      read: { try XCTUnwrap(sources[$0]) },
      digest: tool.sha256Hex(of:))
    expect(report.registered["text"]) == ["cohere2_moe", "mimo_v2", "mimo_v2_flash"]
    expect(report.addedFactoryKeys?["text"]) == ["cohere2_moe"]
    expect(report.removedFactoryKeys?["vision"]).to(contain("qwen3_omni_moe"))
    expect(report.addedFactoryKeys?["vision"]) == ["llava", "new_omni"]
    expect(report.unmatchedVision).toNot(contain("llava"))
    expect(report.unmatchedText).toNot(contain("cohere2_moe"))
    expect(report.registrySha256["qwen3_omni_admission"]) == tool.sha256Hex(of: admission)
    expect(report.registrySha256["text"]) == tool.sha256Hex(of: language)
    expect(report.commit) == "test-revision"
    expect {
      try report.compare(
        root: tool.repoRoot, revision: "broken", read: { _ in Data() }, digest: tool.sha256Hex(of:))
    }.to(throwError())
  }
}
