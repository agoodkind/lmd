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
      let trackedChanges = try runCapturedStdout(
        "git", ["status", "--porcelain", "--untracked-files=no"]
      ).output
      // The shared workflow puts its swift-makefile checkout next to the LMD sources.
      let untrackedInputs = try runCapturedStdout(
        "git",
        ["ls-files", "--others", "--exclude-standard", "--", ".", ":(exclude,top).swift-makefile"]
      ).output
      guard trackedChanges.isEmpty, untrackedInputs.isEmpty else {
        Output.debug("release build stamp unavailable for a modified checkout")
        return nil
      }
      let dependencies = try dependencyStamp()
      let tag = environment.values["RELEASE_TAG"] ?? ""
      guard let shader = try swiftLMMetalStamp(dependencies: dependencies),
        let metal = try metallibStampInputs(),
        let nax = try naxStampInputs(
          context: makeNaxBuildContext(
            kernelsDirectory: mlxKernels,
            output: naxLibraryDirectory(),
            deploymentTarget: hostDeploymentTarget),
          presentSources: presentNaxSources(in: mlxKernels))
      else {
        return nil
      }
      let swiftLMStamp = try swiftLMArtifactStamp(dependencies: dependencies, shader: shader)
      let head = try runCapturedStdout("git", ["rev-parse", "HEAD"]).output
        .trimmingCharacters(in: .whitespacesAndNewlines)
      let payload = "\(head)\n\(swiftLMStamp)\n\(metal)\n\(nax)\n\(tag)"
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
    let kernels = presentNaxSources(in: mlxKernels).flatMap { source in
      let stem = (source as NSString).lastPathComponent
      return ["nax/\(stem).metallib", "swiftlm/nax/\(stem).metallib"]
    }
    let requiredPaths =
      productBinaries + kernels + [
        "swiftlm/SwiftLM",
        "swiftlm/default.metallib",
        "swiftlm/LICENSE.ggml",
        "pdf.sb",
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
    let digest = sha256Hex(of: Data(key.utf8))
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

  func currentToolchainIdentity() -> String? {
    guard let metalVersion = metalCompilerIdentity() else {
      return nil
    }
    do {
      let swiftVersion = try runCapturedStdout("swift", ["--version"]).output
        .trimmingCharacters(in: .whitespacesAndNewlines)
      guard !swiftVersion.isEmpty else {
        return nil
      }
      return "\(swiftVersion)\n\(metalVersion)"
    } catch {
      Output.notice("artifact cache toolchain identity unavailable error=\(error)")
      return nil
    }
  }

  func sha256Hex(of data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }

  func metalCompilerIdentity() -> String? {
    Output.debug("metalCompilerIdentity")
    do {
      let output = try runCaptured("xcrun", ["-sdk", "macosx", "metal", "--version"]).output
      guard let compiler = Self.metalVersion(from: output) else { return nil }
      return try "\(compiler)\nxcode=\(xcodeBuildVersion())\nsdk=\(sdkBuildVersion("macosx"))"
    } catch {
      Output.debug("metal version probe failed error=\(error)")
      return nil
    }
  }

  static func metalVersion(from output: String) -> String? {
    // The compiler reports its version before the runner-specific InstalledDir.
    output.split(whereSeparator: \.isNewline)
      .lazy
      .map { $0.trimmingCharacters(in: .whitespaces) }
      .first { $0.hasPrefix("Apple metal version ") }
  }

  func tuistStampInputs(metalDependencies: String? = nil) -> String? {
    let trackedFiles = [
      "Tuist/Package.swift",
      "Tuist/Package.resolved",
      "Project.swift",
      "Tuist.swift",
    ]
    let inputs = metalDependencies == nil ? ["Products/Patched/inputs"] : []
    var lines = metalDependencies.map { [$0] } ?? []
    for relative in inputs + trackedFiles {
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

  func metallibStampInputs() throws -> String? {
    let dependencies = try metalDependencyStamp(root: repoRoot, prepared: dependencyStamp())
    let sources = patchedSwiftLM.appendingPathComponent("mlx-swift/Source/Cmlx/mlx-generated/metal")
    let digest = try shaderTreeDigest(in: sources)
    guard let projectInputs = tuistStampInputs(metalDependencies: dependencies),
      let toolchain = currentToolchainIdentity()
    else {
      return nil
    }
    let deployment = environment.values["MACOSX_DEPLOYMENT_TARGET", default: ""]
    return "\(projectInputs)\n\(toolchain)\nsources=\(digest)\ndeployment=\(deployment)"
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
    context: NaxBuildContext,
    presentSources: [String]
  ) throws -> String? {
    Output.debug("naxStampInputs kernels=\(presentSources.count)")
    let inputs = try metalDependencyStamp(root: repoRoot, prepared: dependencyStamp())
    guard let compiler = metalCompilerIdentity() else { return nil }
    return try naxStamp(
      context: context, presentSources: presentSources, dependencies: inputs, compiler: compiler)
  }

  func naxStamp(
    context: NaxBuildContext, presentSources: [String], dependencies: String, compiler: String
  ) throws -> String {
    let sources = try shaderTreeDigest(in: context.kernelsDirectory)
    return [
      dependencies, compiler, "sources=\(sources)",
      "compile=\(context.compileFlags.joined(separator: " "))",
      "link=\(context.linkFlags.joined(separator: " "))",
      "kernels=\(presentSources.sorted().joined(separator: ","))",
    ].joined(separator: "\n") + "\n"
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
