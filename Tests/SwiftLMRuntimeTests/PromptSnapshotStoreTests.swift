//
//  PromptSnapshotStoreTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class PromptSnapshotStoreTests: XCTestCase {
  private let root = FileManager.default.temporaryDirectory.resolvingSymlinksInPath()
    .appendingPathComponent(UUID().uuidString)
  private let model = ModelDescriptor(
    id: "example", displayName: "Model", path: "/models/vendor/Model", slug: "vendor/Model")
  private let other = ModelDescriptor(
    id: "other", displayName: "Model", path: "/models/vendor/Other", slug: "vendor/Other")
  private let manager = FileManager.default
  private let digestLength = 64

  override func setUpWithError() throws {
    try super.setUpWithError()
    try manager.createDirectory(at: root, withIntermediateDirectories: false)
  }

  override func tearDownWithError() throws {
    try manager.removeItem(at: root)
    try super.tearDownWithError()
  }

  private func bucket(_ entry: ModelDescriptor) -> URL {
    let name = SHA256.hash(data: Data(entry.path.utf8)).map { String(format: "%02x", $0) }.joined()
    return root.appendingPathComponent(name)
  }

  private func name(_ digit: String) -> String {
    String(repeating: digit, count: digestLength) + ".safetensors"
  }

  private func fixture(_ entry: ModelDescriptor, digit: String) throws -> URL {
    let directory = bucket(entry)
    try manager.createDirectory(at: directory, withIntermediateDirectories: true)
    let file = directory.appendingPathComponent(name(digit))
    try Data("test".utf8).write(to: file)
    try manager.setAttributes([.posixPermissions: 0], ofItemAtPath: file.path)
    return file
  }

  func testSharedBlocksCountTowardBytesAndClearWithTheirManifests() throws {
    let store = PromptSnapshotStore(root: root)
    _ = try fixture(model, digit: "a")
    _ = try fixture(model, digit: "b")
    let prefix = String(repeating: "c", count: digestLength)
    let block = bucket(model).appendingPathComponent(prefix + ".block.safetensors")
    let ignored = bucket(model).appendingPathComponent(prefix + ".other.safetensors")
    try Data("shared".utf8).write(to: block)
    try Data("ignored".utf8).write(to: ignored)
    let usage = try XCTUnwrap(store.list(models: [model]).first)
    expect(usage.count) == 2
    expect(usage.bytes) == 14
    let removed = try store.clear(model: model.id, models: [model]) { $0 == usage }
    expect(removed) == usage
    expect(self.manager.fileExists(atPath: block.path)) == false
    expect(self.manager.fileExists(atPath: ignored.path)) == true
  }

  func testListsMetadataAndClearsOnlyConfirmedRegularSnapshots() throws {
    let store = PromptSnapshotStore(root: root)
    let models = [model, other]
    let chosen = try fixture(model, digit: "a")
    let untouched = try fixture(other, digit: "b")
    let directory = bucket(model)
    let link = directory.appendingPathComponent(name("c"))
    try manager.createSymbolicLink(at: link, withDestinationURL: untouched)
    let folder = directory.appendingPathComponent(name("d"))
    try manager.createDirectory(at: folder, withIntermediateDirectories: false)
    let ignored = [".temp.safetensors", "other.safetensors", name("E"), name("z"), "model.bin"]
    for filename in ignored {
      try Data().write(to: directory.appendingPathComponent(filename))
    }
    let listing = try store.list(models: models)
    expect(listing.map(\.model)) == ["vendor/Model", "vendor/Other"]
    expect(listing.map(\.count)) == [1, 1]
    let size = Int64("test".utf8.count)
    expect(listing.map(\.bytes)) == [size, size]
    let canceled = try store.clear(model: model.id, models: models) { _ in false }
    expect(canceled) == nil
    expect(self.manager.fileExists(atPath: chosen.path)) == true
    let removed = try store.clear(model: "vendor/Model", models: models) { usage in
      expect(usage) == listing[0]
      _ = try self.fixture(self.model, digit: "f")
      return true
    }
    expect(removed) == listing[0]
    expect(self.manager.fileExists(atPath: chosen.path)) == false
    expect(self.manager.fileExists(atPath: untouched.path)) == true
    expect(self.manager.fileExists(atPath: folder.path)) == true
    expect(try self.manager.destinationOfSymbolicLink(atPath: link.path)) == untouched.path
    for filename in ignored {
      expect(self.manager.fileExists(atPath: directory.appendingPathComponent(filename).path))
        == true
    }
    expect(try store.list(models: models)) == listing
  }

  func testRejectsAmbiguousNamesAndSkipsSymlinkedModelDirectories() throws {
    let store = PromptSnapshotStore(root: root)
    let models = [model, other]
    let file = try fixture(other, digit: "b")
    try manager.createSymbolicLink(at: bucket(model), withDestinationURL: bucket(other))
    expect {
      try store.clear(model: "Model", models: models) { _ in true }
    }.to(throwError(PromptSnapshotStore.StoreError.ambiguousModel))
    let result = try store.clear(model: model.path, models: models) { _ in
      fail("A model directory symlink cannot authorize clearing another model.")
      return false
    }
    expect(result?.count) == 0
    expect(self.manager.fileExists(atPath: file.path)) == true
    expect(try store.list(models: models).map(\.model)) == ["vendor/Other"]
  }

  func testRejectsSymlinkedRootWithoutDeletingData() throws {
    let link = root.appendingPathComponent("redirect")
    let file = try fixture(model, digit: "f")
    try manager.createSymbolicLink(at: link, withDestinationURL: root)
    let store = PromptSnapshotStore(root: link)
    expect {
      try store.clear(model: self.model.id, models: [self.model]) { _ in true }
    }.to(throwError())
    expect(self.manager.fileExists(atPath: file.path)) == true
  }
}
