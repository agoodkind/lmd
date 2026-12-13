//
//  HubPullTests.swift
//  IntegrationTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMControl
import SwiftLMRuntime
import XCTest

final class HubPullTests: XCTestCase {
  func testSelectedGGUFCreatesOneCatalogEntry() async throws {
    let environment = ProcessInfo.processInfo.environment
    guard environment["LMD_XPC_USE_LAUNCHD_DAEMON"] == "1",
      let service = environment["LMD_TEST_HUB_SERVICE"],
      service.hasPrefix("io.goodkind.lmd.control.test"),
      let home = environment["LMD_TEST_HUB_HOME"], home.hasPrefix("/"),
      URL(fileURLWithPath: home).resolvingSymlinksInPath()
        != URL.homeDirectory.resolvingSymlinksInPath()
    else {
      throw XCTSkip("Set LMD_TEST_HUB_SERVICE and LMD_TEST_HUB_HOME for an isolated test broker.")
    }
    let slug = "doji-tech/tiny-random-Qwen2ForCausalLM-GGUF"
    let file = "model-q8_0.gguf"
    let root = URL(fileURLWithPath: home)
    let models = root.appending(path: ".lmstudio/models")
    let hub = root.appending(path: ".cache/huggingface/hub")
    let catalog = ModelCatalog(roots: [models.path, hub.path])
    let destination = models.appending(path: slug).appending(path: file)
    let client = try BrokerClient(serviceName: service)
    defer { client.close() }
    let selection = HubSelection(format: .gguf, file: file)
    var reported: String?
    for try await event in client.pull(slug: slug, selection: selection) {
      if case .started(_, let path) = event { reported = path }
    }
    let paths = catalog.ggufVariants()
      .map { URL(fileURLWithPath: $0.firstPath) }
      .filter { $0.lastPathComponent == file }
    expect(paths.count) == 1
    let saved = try XCTUnwrap(paths.first)
    let original = URL(fileURLWithPath: try XCTUnwrap(reported))
    let identity = try inode(destination)
    expect(try self.inode(saved)) == identity
    expect(try self.inode(original)) == identity
  }

  private func inode(_ url: URL) throws -> UInt64 {
    let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
    return try XCTUnwrap(attributes[.systemFileNumber] as? NSNumber).uint64Value
  }
}
