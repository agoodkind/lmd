//
//  InferenceCheckpointManifestTests.swift
//  LMDTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import lmd

final class InferenceCheckpointManifestTests: XCTestCase {
  private func entry(_ repo: String, status: String, path: String) -> String {
    """
    {"repo":"\(repo)","revision":"abc","role":"embedding","wave":"A","pairs_with":[],
     "quantization":"bfloat16","size_bytes":1024,"local_path":"\(path)","status":"\(status)",
     "note":"","on_disk_bytes":1024}
    """
  }

  func testDownloadedReturnsOnlyDownloadedEntries() throws {
    let ready = entry("org/ready", status: "downloaded", path: "/ready")
    let partial = entry("org/partial", status: "pending", path: "/partial")
    let manifest = try InferenceCheckpointManifest(data: Data("[\(ready),\(partial)]".utf8))

    let checkpoint = try manifest.downloaded("org/ready")
    expect(checkpoint.localPath) == "/ready"
    expect(checkpoint.sizeBytes) == 1_024
    expect(checkpoint.pairsWith).to(beEmpty())
    expect(try manifest.downloaded("org/partial")).to(throwError())
    expect(try manifest.downloaded("org/absent")).to(throwError())
  }

  func testLinkCreatesCatalogEntryForEachCheckpoint() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let store = root.appendingPathComponent("store with space/model")
    try FileManager.default.createDirectory(at: store, withIntermediateDirectories: true)
    let json = "[\(entry("org/model", status: "downloaded", path: store.path))]"
    let checkpoint = try InferenceCheckpointManifest(data: Data(json.utf8)).downloaded("org/model")
    let catalog = root.appendingPathComponent("catalog")

    try InferenceCheckpointManifest.link([checkpoint], into: catalog)

    let link = catalog.appendingPathComponent("org/model")
    expect(try FileManager.default.destinationOfSymbolicLink(atPath: link.path)) == store.path
  }

  func testLinkRejectsRepositoryNamesOutsideTheCatalog() throws {
    let json = "[\(entry("../model", status: "downloaded", path: "/model"))]"
    let checkpoint = try InferenceCheckpointManifest(data: Data(json.utf8)).downloaded("../model")
    let catalog = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)

    expect(try InferenceCheckpointManifest.link([checkpoint], into: catalog)).to(throwError())
    expect(FileManager.default.fileExists(atPath: catalog.path)) == false
  }
}
