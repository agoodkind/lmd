//
//  DevTool+MetalInputs.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation

extension DevTool {
  var mlxKernels: URL {
    patchedSwiftLM.appendingPathComponent("mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels")
  }

  var hostDeploymentTarget: String {
    let version = ProcessInfo.processInfo.operatingSystemVersion
    return "\(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
  }

  private struct MetalCatalog: Decodable {
    struct Patch: Codable {
      let path: String
      let sha256: String
      let expectedTree: String
    }

    struct Submodule: Codable {
      let path: String
      let upstreamCommit: String
      let upstreamRepository: String
      let archiveSha256: String
    }

    struct Profile: Codable {
      let name: String
      let patch: Patch
    }

    struct Source: Codable {
      let upstreamRepository: String
      let upstreamCommit: String
      let archiveSha256: String
      let archiveGitlinks: [String: String]
      let archiveSubmodules: [Submodule]?
      let patches: [Patch]
      let profiles: [Profile]
      let buildProfile: String?
      let buildPatch: Patch?
    }

    let sources: [Source]
  }

  // Preparation verifies patch checksums and trees before writing the two input digests.
  // Only the mlx-swift record supplies code to the shader compilers.
  func metalDependencyStamp(root: URL, prepared: String) throws -> String {
    let manifest = try Data(contentsOf: root.appendingPathComponent("patches/manifest.json"))
    let script = try Data(
      contentsOf: root.appendingPathComponent("Tools/prepare-sources/main.swift"))
    let preparation = sha256Hex(of: script)
    guard prepared == "\(sha256Hex(of: manifest))\n\(preparation)" else {
      throw ToolError.failure("Dependency inputs changed. Run make prepare-sources.")
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let catalog = try decoder.decode(MetalCatalog.self, from: manifest)
    let matches = catalog.sources.filter { $0.upstreamRepository == "ml-explore/mlx-swift" }
    guard matches.count == 1, let source = matches.first else {
      throw ToolError.failure("Check the mlx-swift source in patches/manifest.json.")
    }
    try verifyMetalPatches(source, root: root)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let record = try encoder.encode(source)
    return "mlx-swift=\(sha256Hex(of: record))\nprepare=\(preparation)"
  }

  private func verifyMetalPatches(_ source: MetalCatalog.Source, root: URL) throws {
    var selected = source.patches
    if let profile = source.buildProfile {
      guard let entry = source.profiles.first(where: { $0.name == profile }) else {
        throw ToolError.failure("Missing mlx-swift build profile \(profile).")
      }
      selected.append(entry.patch)
    }
    if let patch = source.buildPatch { selected.append(patch) }
    for patch in selected {
      let path = patch.path
      let expected = patch.sha256
      let file = root.appendingPathComponent("patches").appendingPathComponent(path)
      guard try sha256Hex(of: Data(contentsOf: file)) == expected else {
        throw ToolError.failure("SHA-256 mismatch for \(file.path)")
      }
    }
  }

  // Hash the relative directory structure and bytes, including shared kernel headers.
  func shaderTreeDigest(in directory: URL) throws -> String {
    let entries = try fileManager.contentsOfDirectory(
      at: directory,
      includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey],
      options: [.skipsHiddenFiles])
    var lines: [String] = []
    for entry in entries {
      let info = try entry.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey])
      if info.isDirectory == true {
        lines.append("directory=\(entry.lastPathComponent):\(try shaderTreeDigest(in: entry))")
      } else if info.isRegularFile == true {
        let digest = try sha256Hex(of: Data(contentsOf: entry))
        lines.append("file=\(entry.lastPathComponent):\(digest)")
      } else {
        throw ToolError.failure("Unexpected shader input at \(entry.path)")
      }
    }
    guard !lines.isEmpty else {
      throw ToolError.failure("Missing shader sources in \(directory.path)")
    }
    return sha256Hex(of: Data(lines.sorted().joined(separator: "\n").utf8))
  }

  func sdkBuildVersion(_ sdk: String) throws -> String {
    let build = try runCapturedStdout(
      "xcrun", ["--sdk", sdk, "--show-sdk-build-version"]
    ).output.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !build.isEmpty else {
      throw ToolError.failure("xcrun did not report the SDK build version for \(sdk)")
    }
    return build
  }

  func xcodeBuildVersion() throws -> String {
    let developer = try runCapturedStdout("xcode-select", ["-p"]).output
      .trimmingCharacters(in: .whitespacesAndNewlines)
    guard !developer.isEmpty else {
      throw ToolError.failure("xcode-select did not report a developer directory.")
    }
    let plist = URL(fileURLWithPath: developer).deletingLastPathComponent()
      .appendingPathComponent("version.plist")
    let info = try PropertyListDecoder().decode(
      [String: String].self, from: Data(contentsOf: plist))
    guard let build = info["ProductBuildVersion"], !build.isEmpty else {
      throw ToolError.failure("Missing ProductBuildVersion in \(plist.path)")
    }
    return build
  }
}
