//
//  D1OmniCatalogTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMCore
@testable import SwiftLMRuntime

final class D1OmniCatalogTests: XCTestCase {
  func testOmniMetadataRoutesToDecisionsWithImageAndAudioCapabilities() throws {
    let files = FileManager.default
    let directory = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try files.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let path = directory.appendingPathComponent("config.json")
    let config = """
      {
        "model_type": "d1_omni",
        "vision_config": {
          "model_type": "siglip2_vision_model", "hidden_size": 32,
          "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2
        },
        "audio_config": {}
      }
      """
    try Data(config.utf8).write(to: path)
    let kind = ModelCatalog.inferModelKind(
      modelDir: directory.path, displayName: "omni-embedding", slug: nil, fileManager: files)
    expect(kind) == .chat
    expect(
      ModelCatalog.inferModelCapabilities(
        modelDir: directory.path, kind: kind, fileManager: files))
      == ModelCapabilities(vision: true, audio: true)

    let malformed = config.replacingOccurrences(
      of: #""num_attention_heads": 2"#, with: #""num_attention_heads": 0"#)
    try Data(malformed.utf8).write(to: path)
    expect(
      ModelCatalog.inferModelCapabilities(
        modelDir: directory.path, kind: kind, fileManager: files)) == .textOnly
  }
}
