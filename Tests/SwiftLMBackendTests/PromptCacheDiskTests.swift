//
//  PromptCacheDiskTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import LMDServing
import MLX
import MLXLMCommon
import Nimble
import XCTest

final class PromptCacheDiskTests: XCTestCase {
  func testStoredAttentionRestoresExistingCacheFilesAndContinuesDecoding() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    try Device.withDefaultDevice(.cpu) {
      try StoredAttentionCache.register()
      let formats: [(AttentionCacheFormat, String)] = [
        (.bf16, "BF16AttentionCache.v1"),
        (.int8, "SignedInt8AttentionCache.v1"),
        (.nvfp4, "Qwen4NVFP4Cache.v1"),
      ]
      let keys = MLXArray(0..<128).asType(.float32).reshaped(1, 1, 2, 64)
      for (format, name) in formats {
        let original = try StoredAttentionCache.make(kvHeads: 1, headDim: 64, format: format)
        _ = original.update(keys: keys, values: -keys)
        let file = directory.appendingPathComponent("\(name).safetensors")
        let arrays = Dictionary(
          uniqueKeysWithValues: original.state.enumerated().map { ("0.\($0.offset)", $0.element) })
        // Write the old metadata directly. The usual save call registers the cache type.
        try save(
          arrays: arrays,
          metadata: ["0.0.0": "2", "0.0.1": "1", "0.0.2": "64", "2.0": name],
          url: file)
        let snapshot = try loadPromptCacheSnapshot(url: file)
        let restored = try XCTUnwrap(snapshot.cache.first as? StoredAttentionCache)
        expect(restored.format) == format
        let expected = original.update(keys: -keys, values: keys)
        let actual = restored.update(keys: -keys, values: keys)
        expect(restored.offset) == 4
        expect(actual.0.asArray(Float.self)) == expected.0.asArray(Float.self)
        expect(actual.1.asArray(Float.self)) == expected.1.asArray(Float.self)
      }
    }
  }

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
