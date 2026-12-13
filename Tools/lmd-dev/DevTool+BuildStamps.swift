//
//  DevTool+BuildStamps.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-06.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Foundation
import LMDToolSupport

// MARK: - Build stamps

extension DevTool {
  var patchedSwiftLM: URL {
    repoRoot.appendingPathComponent("Products/Patched/SwiftLM")
  }

  func dependencyStamp() throws -> String {
    let inputs = repoRoot.appendingPathComponent("Products/Patched/inputs")
    return try String(contentsOf: inputs, encoding: .utf8)
  }

  func tuistStampURL() -> URL {
    repoRoot.appendingPathComponent("Tuist/.build/.tuist-generated-sha")
  }

  func metallibStampURL(configuration: String) -> URL {
    derivedProductsDirectory(configuration: configuration)
      .appendingPathComponent(".metallib-built-sha")
  }

  func naxStampURL(in output: URL) -> URL {
    output.appendingPathComponent(".nax-built-sha")
  }

  func releaseBuildStampURL() -> URL {
    releaseBuildDirectory().appendingPathComponent(".release-built-sha")
  }

  func currentReleaseBuildStamp() -> String? {
    do {
      let head = try runCaptured("git", ["rev-parse", "HEAD"]).output
        .trimmingCharacters(in: .whitespacesAndNewlines)
      let status = try runCaptured("git", ["status", "--porcelain"]).output
      let dependencies = try dependencyStamp()
      let payload = "\(head)\n\(dependencies)\n\(status)"
      return sha256Hex(of: Data(payload.utf8))
    } catch {
      Output.debug("release build stamp unavailable error=\(error)")
      return nil
    }
  }

  func hasCurrentReleaseBuild() -> Bool {
    guard let expected = currentReleaseBuildStamp(),
      readStamp(at: releaseBuildStampURL()) == expected
    else {
      return false
    }
    let requiredPaths =
      productBinaries + [
        "swiftlm/SwiftLM",
        "swiftlm/default.metallib",
        "default.metallib",
        "mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib",
      ]
    for relative in requiredPaths {
      let path = releaseBuildDirectory().appendingPathComponent(relative).path
      if !fileManager.fileExists(atPath: path) {
        return false
      }
    }
    return true
  }

  func readStamp(at url: URL) -> String? {
    do {
      return try String(contentsOf: url, encoding: .utf8)
    } catch {
      Output.debug("stamp read miss path=\(url.path) error=\(error)")
      return nil
    }
  }

  func writeStamp(_ content: String, to url: URL) throws {
    Output.debug("writeStamp path=\(url.path)")
    try fileManager.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try content.write(to: url, atomically: true, encoding: .utf8)
  }

  func poolArtifactDirectory(namespace: String, key: String) -> URL? {
    guard
      let poolRoot = environment.values["SWIFT_MK_POOL_CACHE_ROOT"]?
        .trimmingCharacters(in: .whitespacesAndNewlines),
      !poolRoot.isEmpty
    else {
      return nil
    }
    var isDirectory: ObjCBool = false
    guard fileManager.fileExists(atPath: poolRoot, isDirectory: &isDirectory),
      isDirectory.boolValue
    else {
      return nil
    }
    guard let toolchain = currentToolchainIdentity() else {
      return nil
    }
    let digest = sha256Hex(of: Data("\(key)\n\(toolchain)".utf8))
    return URL(fileURLWithPath: poolRoot)
      .appendingPathComponent(namespace)
      .appendingPathComponent(digest)
  }

  func publishPoolDirectory(from source: URL, to destination: URL) {
    do {
      let parent = destination.deletingLastPathComponent()
      try fileManager.createDirectory(at: parent, withIntermediateDirectories: true)
      if fileManager.fileExists(atPath: destination.path) {
        return
      }
      let tempName = ".\(destination.lastPathComponent).\(UUID().uuidString)"
      let temp = parent.appendingPathComponent(tempName)
      try fileManager.copyItem(at: source, to: temp)
      do {
        try fileManager.moveItem(at: temp, to: destination)
      } catch {
        Output.notice("pool cache move skipped path=\(destination.path) error=\(error)")
        do {
          try fileManager.removeItem(at: temp)
        } catch {
          Output.notice("pool cache temp cleanup failed path=\(temp.path) error=\(error)")
        }
      }
    } catch {
      Output.notice("pool cache publish skipped path=\(destination.path) error=\(error)")
    }
  }

  private func currentToolchainIdentity() -> String? {
    do {
      let devDir = try runCapturedStdout("xcode-select", ["-p"]).output
        .trimmingCharacters(in: .whitespacesAndNewlines)
      let swiftVersion = try runCapturedStdout("swift", ["--version"]).output
        .trimmingCharacters(in: .whitespacesAndNewlines)
      let metalVersion = try runCaptured("xcrun", ["metal", "--version"]).output
        .trimmingCharacters(in: .whitespacesAndNewlines)
      guard !devDir.isEmpty, !swiftVersion.isEmpty, !metalVersion.isEmpty else {
        return nil
      }
      return "\(devDir)\n\(swiftVersion)\n\(metalVersion)"
    } catch {
      Output.notice("pool cache toolchain identity unavailable error=\(error)")
      return nil
    }
  }

  func sha256Hex(of data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }

  func metalCompilerVersion() -> String? {
    Output.debug("metalCompilerVersion")
    do {
      let output = try runCaptured("xcrun", ["-sdk", "macosx", "metal", "--version"]).output
      let firstLine = output.split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
      let trimmed = firstLine.trimmingCharacters(in: .whitespacesAndNewlines)
      return trimmed.isEmpty ? nil : trimmed
    } catch {
      Output.debug("metal version probe failed error=\(error)")
      return nil
    }
  }

  func tuistStampInputs() -> String? {
    let trackedFiles = [
      "Products/Patched/inputs",
      "Tuist/Package.swift",
      "Tuist/Package.resolved",
      "Project.swift",
      "Tuist.swift",
    ]
    var lines: [String] = []
    for relative in trackedFiles {
      let url = repoRoot.appendingPathComponent(relative)
      do {
        let data = try Data(contentsOf: url)
        lines.append("\(relative)=\(sha256Hex(of: data))")
      } catch {
        Output.debug("tuist stamp missing input path=\(url.path) error=\(error)")
        return nil
      }
    }
    return lines.joined(separator: "\n") + "\n"
  }

  func metallibStampInputs() -> String? {
    let resolvedURL = repoRoot.appendingPathComponent("Tuist/Package.resolved")
    guard let metalVersion = metalCompilerVersion() else {
      return nil
    }
    do {
      let data = try Data(contentsOf: resolvedURL)
      return try dependencyStamp()
        + "\ntuist_resolved=\(sha256Hex(of: data))\nmetal=\(metalVersion)\n"
    } catch {
      Output.debug("metallib stamp missing Tuist/Package.resolved error=\(error)")
      return nil
    }
  }

  func hasValidMetallibBundle(configuration: String, expectedStamp: String) -> Bool {
    let defaultMetallib = derivedProductsDirectory(configuration: configuration)
      .appendingPathComponent("mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib")
    guard fileManager.fileExists(atPath: defaultMetallib.path) else {
      return false
    }
    return readStamp(at: metallibStampURL(configuration: configuration)) == expectedStamp
  }

  func reuseMetallibBundle(
    from sourceConfiguration: String,
    to destinationConfiguration: String,
    stamp: String
  ) throws {
    Output.debug("reuseMetallibBundle from=\(sourceConfiguration) to=\(destinationConfiguration)")
    let sourceBundle = derivedProductsDirectory(configuration: sourceConfiguration)
      .appendingPathComponent("mlx-swift_Cmlx.bundle")
    let destinationProducts = derivedProductsDirectory(configuration: destinationConfiguration)
    try fileManager.createDirectory(at: destinationProducts, withIntermediateDirectories: true)
    try copyReplacingItem(
      at: sourceBundle,
      to: destinationProducts.appendingPathComponent("mlx-swift_Cmlx.bundle")
    )
    try writeStamp(stamp, to: metallibStampURL(configuration: destinationConfiguration))
  }

  func naxStampInputs(
    deploymentTarget: String,
    presentSources: [String]
  ) -> String? {
    Output.debug("naxStampInputs kernels=\(presentSources.count)")
    guard let metalVersion = metalCompilerVersion() else {
      return nil
    }
    do {
      let inputs = try dependencyStamp()
      let kernelList = presentSources.sorted().joined(separator: ",")
      return [
        "mlx-swift=\(inputs)",
        "deployment=\(deploymentTarget)",
        "metal=\(metalVersion)",
        "kernels=\(kernelList)",
      ].joined(separator: "\n") + "\n"
    } catch {
      Output.debug("nax stamp input missing error=\(error)")
      return nil
    }
  }

  func naxOutputIsCurrent(
    in output: URL,
    presentSources: [String],
    expectedStamp: String
  ) -> Bool {
    guard readStamp(at: naxStampURL(in: output)) == expectedStamp else {
      return false
    }
    for source in presentSources {
      let stem = (source as NSString).lastPathComponent
      let metallib = output.appendingPathComponent(stem + ".metallib")
      if !fileManager.fileExists(atPath: metallib.path) {
        return false
      }
    }
    return true
  }
}
