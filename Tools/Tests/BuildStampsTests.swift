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
  private func workspace(_ tool: DevTool) throws -> URL {
    let root = try tool.temporaryDirectory(prefix: "shader-cache")
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    return root
  }

  func testSilentBuildAcceptsUnchangedProductsAndRejectsAReplacedLicense() throws {
    let tool = try DevTool()
    let root = try workspace(tool)
    for path in ["nax", "swiftlm/nax"] {
      let directory = root.appending(path: path)
      try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
      for source in naxKernelSources {
        let name = URL(fileURLWithPath: source).lastPathComponent + ".metallib"
        try Data([1]).write(to: directory.appending(component: name))
      }
    }
    let license = "swiftlm/LICENSE.ggml"
    let products = productBinaries + ["default.metallib", "swiftlm/SwiftLM", license]
    for name in products {
      try Data([1]).write(to: root.appending(path: name))
    }

    let count = try tool.verifyBuildReuse(in: root) { "" }
    expect(count) == products.count + 2 * naxKernelSources.count
    expect(
      try tool.verifyBuildReuse(in: root) {
        try Data([2]).write(to: root.appending(path: license))
        return ""
      }
    ).to(throwError())
  }

  func testSwiftLMRebuildsAfterChangesToLinkedSources() throws {
    let tool = try DevTool()
    let root = try workspace(tool)
    let directories = [
      "Packages/LMDModels/Sources", "Packages/LMDGGUF/Sources", "Packages/LMDWeights/Sources",
      "Packages/Inference", "Sources/AppLogger",
    ]
    var files = try directories.map { path in
      let directory = root.appendingPathComponent(path)
      try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
      let file = directory.appendingPathComponent("Model.swift")
      try Data([1]).write(to: file)
      return file
    }
    for name in ["LMDModels", "LMDGGUF", "LMDWeights"] {
      let manifest = root.appendingPathComponent("Packages/\(name)/Package.swift")
      try Data([1]).write(to: manifest)
      files.append(manifest)
    }

    func stamp() throws -> String {
      try tool.swiftLMArtifactStamp(root: root, dependencies: "deps", shader: "metal")
    }
    for file in files {
      let previous = try stamp()
      try Data([2]).write(to: file)
      expect(try stamp()) != previous
    }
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
      server: String = "c",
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
           "archive_sha256":"lm","archive_gitlinks":{},"patches":[],"profiles":[]},
          {"upstream_repository":"SharpAI/SwiftLM","upstream_commit":"\(server)",
           "archive_sha256":"server","archive_gitlinks":{},"patches":[],"profiles":[]}
        ]}
        """.utf8)
      let manifest = try write("patches/manifest.json", data)
      return manifest + "\n" + prepare
    }
    let first = try inputs()
    let shader = try tool.metalDependencyStamp(root: root, prepared: first)
    let binary = try tool.swiftLMArtifactStamp(dependencies: first, shader: shader)
    for (server, language) in [("next", "d"), ("c", "next")] {
      let next = try inputs(server: server, language: language)
      let updated = try tool.metalDependencyStamp(root: root, prepared: next)
      expect(updated) == shader
      expect(try tool.swiftLMArtifactStamp(dependencies: next, shader: updated)) != binary
      expect(try tool.metalDependencyStamp(root: root, prepared: first)).to(throwError())
    }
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

  func testNaxKeysIncludeKernelAndHeaderBytesButIgnoreMountPaths() throws {
    let tool = try DevTool()
    let first = try workspace(tool)
    let second = try workspace(tool)
    for root in [first, second] {
      try Data([1]).write(to: root.appendingPathComponent("gemm.metal"))
      try Data([2]).write(to: root.appendingPathComponent("shared.h"))
    }
    func stamp(
      _ root: URL,
      target: String = "27.2.1",
      compiler: String = "metal",
      sources: [String] = ["gemm"]
    ) throws -> String {
      let context = tool.makeNaxBuildContext(
        kernelsDirectory: root, output: root, deploymentTarget: target)
      return try tool.naxStamp(
        context: context, presentSources: sources, dependencies: "mlx", compiler: compiler)
    }
    let key = try stamp(first)
    expect(try stamp(second)) == key
    expect(try stamp(second, target: "27.2.2")) != key
    expect(try stamp(second, compiler: "updated")) != key
    expect(try stamp(second, sources: [])) != key
    try Data([3]).write(to: second.appendingPathComponent("shared.h"))
    expect(try stamp(second)) != key
    try Data([3]).write(to: first.appendingPathComponent("gemm.metal"))
    expect(try stamp(first)) != key
    try tool.writeStamp(key, to: tool.naxStampURL(in: first))
    let valid = tool.naxOutputIsCurrent(in: first, presentSources: ["gemm"], expectedStamp: key)
    expect(valid) == false
  }

  func testSwiftLMMetalCacheChecksIdentityAndContents() throws {
    let tool = try DevTool()
    let cache = try workspace(tool)
    let release = try workspace(tool)
    let output = release.appendingPathComponent("default.metallib")
    let data = Data([1, 2, 3])
    try data.write(to: output)
    func stamp(
      compiler: String = "metal", cmake: String = "sdk=26B118", flags: [String] = ["-DJIT=OFF"]
    ) -> String {
      tool.swiftLMShaderIdentity(
        source: "mlx", kernels: "kernels", compiler: compiler, cmake: cmake, flags: flags)
    }
    let key = stamp()
    try tool.saveSwiftLMMetal(at: output, stamp: key, into: cache)
    try FileManager.default.removeItem(at: output)
    for updated in [stamp(compiler: "next"), stamp(cmake: "sdk=next"), stamp(flags: ["-DJIT=ON"])] {
      expect(try tool.restoreSwiftLMMetal(stamp: updated, from: cache, into: release)) == false
    }
    expect(try tool.restoreSwiftLMMetal(stamp: key, from: cache, into: release)) == true
    expect(try Data(contentsOf: output)) == data
    let cached = cache.appendingPathComponent("default.metallib")
    try Data([3, 2, 1]).write(to: cached)
    expect(try tool.restoreSwiftLMMetal(stamp: key, from: cache, into: release)) == false
    try FileManager.default.removeItem(at: cached)
    expect(try tool.restoreSwiftLMMetal(stamp: key, from: cache, into: release)) == false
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
