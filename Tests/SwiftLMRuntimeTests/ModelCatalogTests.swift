//
//  ModelCatalogTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-30.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class ModelCatalogTests: XCTestCase {
  func testCatalogSelectsVideoAndBidirectionalEmbeddingsFromAdditionalRoot() throws {
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try manager.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? manager.removeItem(at: root) }

    func checkpoint(_ relative: String, _ config: String) throws {
      let directory = root.appendingPathComponent(relative)
      try manager.createDirectory(at: directory, withIntermediateDirectories: true)
      try Data(config.utf8).write(to: directory.appendingPathComponent("config.json"))
      try Data([1]).write(to: directory.appendingPathComponent("model.safetensors"))
    }

    try checkpoint(
      "nvidia/code",
      #"{"model_type":"mistralbidirectional","architectures":["MistralBiDirectionalModel"]}"#)
    try checkpoint(
      "models--local--clip/snapshots/revision",
      #"{"model_type":"gemma4","vision_config":{}}"#)
    try checkpoint("other/text", #"{"model_type":"gemma4_text"}"#)
    try checkpoint("other/embedding", #"{"model_type":"bert"}"#)
    let roots = try ModelCatalog.defaultRoots(
      environment: ["LMD_MODEL_ROOTS_JSON": "[\"\(root.path)\"]"])
    let catalog = try ModelCatalog(roots: [XCTUnwrap(roots.last)])
    let models = catalog.allModels()
    expect(models.compactMap(\.slug)) == ["local/clip", "nvidia/code"]
    expect(models.map(\.kind)) == [.video, .embedding]
  }
}
