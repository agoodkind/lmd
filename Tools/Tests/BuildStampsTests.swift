//
//  BuildStampsTests.swift
//  LMDDevTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import lmd_dev

final class BuildStampsTests: XCTestCase {
  func testDirectBuildRequiresMake() async throws {
    let tool = try DevTool()
    do {
      try await tool.run(arguments: ["build"])
      XCTFail("lmd-dev accepted a direct build.")
    } catch ToolError.usage(let message) {
      expect(message).to(contain("make build"))
    }
  }

  func testMLXBuildPreservesRemoteCacheAndPrefixMaps() throws {
    let tool = try DevTool()
    let socket = "SWIFT_MK_CAS_REMOTE_SERVICE_PATH"
    let maps = "SWIFT_MK_SWIFTPM_CXX_PREFIX_MAPS"
    let settings = tool.swiftPackageEnvironment(extra: [
      socket: "/tmp/cache.sock", maps: "/existing=/^existing",
    ])
    expect(settings[socket]) == "/tmp/cache.sock"
    expect(settings[maps])
      == "\(tool.patchedSwiftLM.path)/mlx-swift=/^mlx-swift\n/existing=/^existing"
  }

  private func workspace(_ tool: DevTool) throws -> URL {
    let root = try tool.temporaryDirectory(prefix: "shader-cache")
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    return root
  }

  func testOnlyMLXSwiftAndPreparationChangeMetalDependencyIdentity() throws {
    let tool = try DevTool()
    let root = try workspace(tool)
    func write(_ path: String, _ bytes: Data) throws -> String {
      let file = root.appendingPathComponent(path)
      try FileManager.default.createDirectory(
        at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
      try bytes.write(to: file)
      return tool.sha256Hex(of: bytes)
    }
    let script = "Tools/prepare-sources/main.swift"
    let prepare = try write(script, Data([1]))
    let patch = "mlx-swift/local.patch"
    func inputs(
      revision: String = "a",
      nested: String = "b",
      local: UInt8 = 2,
      language: String = "d"
    ) throws -> String {
      let checksum = try write("patches/" + patch, Data([local]))
      let data = Data(
        """
        {"sources":[
          {"upstream_repository":"ml-explore/mlx-swift","upstream_commit":"\(revision)",
           "archive_sha256":"archive","archive_gitlinks":{},"profiles":[],"patches":[],
           "archive_submodules":[{"path":"core","upstream_repository":"ml-explore/mlx",
             "upstream_commit":"\(nested)","archive_sha256":"base"}],
           "build_patch":{"path":"\(patch)","sha256":"\(checksum)","expected_tree":"tree"}},
          {"upstream_repository":"ml-explore/mlx-swift-lm","upstream_commit":"\(language)",
           "archive_sha256":"lm","archive_gitlinks":{},"patches":[],"profiles":[]}
        ]}
        """.utf8)
      let manifest = try write("patches/manifest.json", data)
      return manifest + "\n" + prepare
    }
    let first = try inputs()
    let shader = try tool.metalDependencyStamp(root: root, prepared: first)
    let next = try inputs(language: "next")
    expect(try tool.metalDependencyStamp(root: root, prepared: next)) == shader
    expect(try tool.metalDependencyStamp(root: root, prepared: first)).to(throwError())
    expect(try tool.metalDependencyStamp(root: root, prepared: inputs(revision: "e"))) != shader
    expect(try tool.metalDependencyStamp(root: root, prepared: inputs(nested: "f"))) != shader
    let changed = try inputs(local: 7)
    expect(try tool.metalDependencyStamp(root: root, prepared: changed)) != shader
    _ = try write("patches/" + patch, Data([8]))
    expect(try tool.metalDependencyStamp(root: root, prepared: changed)).to(throwError())
    let current = try inputs()
    _ = try write(script, Data([9]))
    expect(try tool.metalDependencyStamp(root: root, prepared: current)).to(throwError())
  }

  func testMetalVersionIdentifiesCompilerAcrossInstallations() {
    let version = "Apple metal version 32023.922 (metalfe-32023.922.4)"
    let firstInstallation = "\(version)\nInstalledDir: /mnt/first/Metal.xctoolchain"
    let secondInstallation = "\(version)\nInstalledDir: /mnt/second/Metal.xctoolchain"
    let updatedCompiler = "Apple metal version 32023.923 (metalfe-32023.923.1)"

    expect(DevTool.metalVersion(from: firstInstallation)) == version
    expect(DevTool.metalVersion(from: secondInstallation)) == version
    expect(DevTool.metalVersion(from: updatedCompiler)) == updatedCompiler
    expect(DevTool.metalVersion(from: "InstalledDir: /mnt/first/Metal.xctoolchain")) == nil
  }
}
