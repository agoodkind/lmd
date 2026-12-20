//
//  PromptCacheDiskTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDServing
import MLX
import MLXLMCommon
import Nimble
import XCTest

final class PromptCacheDiskTests: XCTestCase {
  func testReopenedStoreRestoresOnlyTheMatchingScopeAndHonorsThePrefixLimit() throws {
    let model = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: model, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: model) }
    for name in ["config.json", "tokenizer.json", "model.safetensors"] {
      try Data("{}".utf8).write(to: model.appendingPathComponent(name))
    }
    let budget: Int64 = 65_536
    func openStore() throws -> PromptCacheDisk {
      try PromptCacheDisk(
        model: model,
        contextSize: nil,
        budget: budget,
        root: model.appendingPathComponent("cache"))
    }
    let prefix = PromptCacheBlock.size
    let tokens = Array(0...prefix)
    let keys = MLXArray(tokens).asType(.float32).reshaped(1, 1, tokens.count, 1)
    let layer = KVCacheSimple()
    _ = layer.update(keys: keys, values: keys)
    let entry = PromptCacheEntry(
      tokens: tokens,
      states: [layer.state],
      metaStates: [layer.metaState],
      digest: "alpha")
    try openStore().save(entry, cache: [layer])

    let store = try openStore()
    let target = KVCacheSimple()
    func restore(_ digest: String) -> Int {
      var search = PromptCacheSearch()
      let lookup = PromptCacheDisk.Lookup(
        tokens: tokens, digest: digest, exceeding: 0, limit: prefix)
      let match = store.best(lookup, cache: [target], search: &search) { _, shared in shared }
      guard let match else { return 0 }
      match.state.restoreLayers(into: [target], length: match.shared)
      return match.shared
    }
    expect(restore("beta")) == 0
    expect(restore("alpha")) == prefix
    expect(target.offset) == prefix
    expect(target.state[0].asArray(Float.self)) == tokens.prefix(prefix).map(Float.init)
    try store.clear()
    expect(try openStore().usage().bytes) == 0
  }
}
