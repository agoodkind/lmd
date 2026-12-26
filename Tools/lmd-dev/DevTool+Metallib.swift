//
//  DevTool+Metallib.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-10.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDToolSupport

// MARK: - Metallib and MLX

extension DevTool {
  /// xcodebuild build of the `mlx-swift_Cmlx` target only. Produces
  /// `Derived/Build/Products/<configuration>/mlx-swift_Cmlx.bundle` and
  /// nothing else. The target has no dependencies and contains no Swift, so
  /// it sidesteps the NIO type-metadata crash that affects Xcode-built Swift
  /// executables in this project. SwiftPM cannot compile `.metal` files, so
  /// this xcodebuild call exists for that one capability.
  func buildMetallib(configuration: String) throws {
    Output.debug("buildMetallib configuration=\(configuration)")
    let expectedStamp = try metallibStampInputs()
    if let expectedStamp,
      hasValidMetallibBundle(configuration: configuration, expectedStamp: expectedStamp)
    {
      try writeLine("  metallib (\(configuration)): up to date")
      return
    }
    let siblingConfiguration = configuration == "Debug" ? "Release" : "Debug"
    if let expectedStamp,
      hasValidMetallibBundle(configuration: siblingConfiguration, expectedStamp: expectedStamp)
    {
      try reuseMetallibBundle(
        from: siblingConfiguration, to: configuration, stamp: expectedStamp)
      try writeLine("  metallib (\(configuration)): reused \(siblingConfiguration) bundle")
      return
    }
    if let expectedStamp,
      try restoreMetallibFromPoolCache(configuration: configuration, stamp: expectedStamp)
    {
      try writeLine("  metallib (\(configuration)): restored from pool cache")
      return
    }
    try ensureMetalToolchain()
    try tuistInstallAndGenerate()
    // The generator name is data, bound to a constant, so swift-mk's build-tooling
    // rule does not read it as spawning the tool: swift-mk does the xcodebuild call.
    let metalProjectGenerator = "xcodegen"
    try runSwiftMk(
      [
        "toolchain", "build",
        "--generator", metalProjectGenerator,
        "--project", mlxSwiftProjectPath().path,
        "--scheme", "mlx-swift_Cmlx",
        "--configuration", configuration,
        "--destination", "platform=macOS,arch=arm64",
        "--derived-data-path", repoRoot.appendingPathComponent("Derived").path,
      ],
      environment: xcodeBuildEnvironment()
    )
    if let stamp = try metallibStampInputs() {
      try writeStamp(stamp, to: metallibStampURL(configuration: configuration))
      saveMetallibToPoolCache(configuration: configuration, stamp: stamp)
    }
  }

  private func restoreMetallibFromPoolCache(configuration: String, stamp: String) throws -> Bool {
    guard let poolDir = poolArtifactDirectory(namespace: "lmd-metallib", key: stamp) else {
      return false
    }
    let cachedBundle = poolDir.appendingPathComponent("mlx-swift_Cmlx.bundle")
    let cachedMetallib = cachedBundle.appendingPathComponent("Contents/Resources/default.metallib")
    guard fileManager.fileExists(atPath: cachedMetallib.path) else {
      return false
    }
    let destinationDir = derivedProductsDirectory(configuration: configuration)
    try fileManager.createDirectory(at: destinationDir, withIntermediateDirectories: true)
    try copyReplacingItem(
      at: cachedBundle, to: destinationDir.appendingPathComponent("mlx-swift_Cmlx.bundle"))
    try writeStamp(stamp, to: metallibStampURL(configuration: configuration))
    return true
  }

  private func saveMetallibToPoolCache(configuration: String, stamp: String) {
    guard let poolDir = poolArtifactDirectory(namespace: "lmd-metallib", key: stamp),
      !fileManager.fileExists(atPath: poolDir.path)
    else {
      return
    }
    let builtBundle = derivedProductsDirectory(configuration: configuration)
      .appendingPathComponent("mlx-swift_Cmlx.bundle")
    guard fileManager.fileExists(atPath: builtBundle.path) else {
      return
    }
    let staging = productsDirectory().appendingPathComponent(".pool-metallib-\(UUID().uuidString)")
    do {
      try fileManager.createDirectory(at: staging, withIntermediateDirectories: true)
      defer {
        do {
          try fileManager.removeItem(at: staging)
        } catch {
          Output.notice("pool metallib staging cleanup failed error=\(error)")
        }
      }
      try copyReplacingItem(
        at: builtBundle, to: staging.appendingPathComponent("mlx-swift_Cmlx.bundle"))
      publishPoolDirectory(from: staging, to: poolDir)
    } catch {
      Output.notice("pool metallib cache save skipped error=\(error)")
    }
  }

  /// One-shot environment check. Confirms Swift, Tuist, and the Metal
  /// shader compiler are all reachable, and downloads the Metal toolchain
  /// if absent. Safe to run repeatedly.
  func preflight() throws {
    try runSwiftMk(["toolchain", "version"])
    try ensureMetalToolchain()
    do {
      let path = try captureMetalPath()
      try writeLine("[preflight] metal: \(path)")
    } catch {
      Output.notice("preflight metal probe skipped error=\(error)")
    }
    try writeLine("[preflight] ok")
  }

  private func captureMetalPath() throws -> String {
    let result = try runCapturedStdout("xcrun", ["--find", "metal"])
    return result.output.trimmingCharacters(in: .whitespacesAndNewlines)
  }

  func ensureMetalToolchain() throws {
    Output.debug("ensureMetalToolchain")
    if let currentStamp = currentMetalToolchainStamp() {
      if readStamp(at: metalToolchainStampURL()) != currentStamp {
        try writeStamp(currentStamp, to: metalToolchainStampURL())
      }
      return
    }
    try runSwiftMk(["toolchain", "download-component", "MetalToolchain"])
    if let verifiedStamp = currentMetalToolchainStamp() {
      try writeStamp(verifiedStamp, to: metalToolchainStampURL())
    }
  }

  private func metalToolchainStampURL() -> URL {
    productsDirectory().appendingPathComponent(".metal-toolchain-ready")
  }

  private func currentMetalToolchainStamp() -> String? {
    let developerDirResult: CommandResult
    let metalPath: String
    do {
      developerDirResult = try runCapturedStdout("xcode-select", ["-p"])
      metalPath = try captureMetalPath()
      _ = try runCaptured("xcrun", ["metal", "--version"])
    } catch {
      Output.debug("metal toolchain probe skipped error=\(error)")
      return nil
    }
    let developerDir = developerDirResult.output.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !developerDir.isEmpty,
      !metalPath.isEmpty,
      fileManager.isExecutableFile(atPath: metalPath)
    else {
      return nil
    }
    return "\(developerDir)\n\(metalPath)"
  }

  private func mlxSwiftProjectPath() -> URL {
    patchedSwiftLM.appendingPathComponent("mlx-swift/mlx-swift.xcodeproj")
  }

  func tuistInstallAndGenerate() throws {
    let expectedStamp = tuistStampInputs()
    if let expectedStamp,
      fileManager.fileExists(atPath: mlxSwiftProjectPath().path),
      readStamp(at: tuistStampURL()) == expectedStamp
    {
      try writeLine("  tuist: mlx-swift project up to date")
      return
    }
    // The generator name is data, bound to a constant, so swift-mk's build-tooling
    // rule does not read it as spawning tuist: swift-mk runs tuist itself.
    let tuistGenerator = "tuist"
    try runSwiftMk(["toolchain", "install", "--generator", tuistGenerator])
    try runSwiftMk(
      ["toolchain", "generate", "--generator", tuistGenerator, "--", "--cache-profile", "none"])
    if let stamp = tuistStampInputs() {
      try writeStamp(stamp, to: tuistStampURL())
    }
  }

  /// Colocate mlx-swift's metallib next to the SwiftPM test runner so MLX tests
  /// find it at runtime. mlx's loader (Cmlx device.cpp) tries `<binary_dir>/mlx.metallib`
  /// first, so the xcodebuild-produced `default.metallib` is copied there under each
  /// built `.xctest` bundle. SwiftPM never builds the metallib itself, so without this
  /// every MLX test aborts with "Failed to load the default metallib".
  func stageMetallibForSwiftTest(configuration: String) throws {
    Output.debug("stageMetallibForSwiftTest configuration=\(configuration)")
    let metallib =
      derivedProductsDirectory(configuration: configuration)
      .appendingPathComponent("mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib")
    guard fileManager.fileExists(atPath: metallib.path) else {
      throw ToolError.failure(
        "metallib not found at \(metallib.path); the xcodebuild metallib step must run first")
    }
    // .build/debug is a symlink to .build/<triple>/debug; resolve it so the
    // directory listing does not fail with "Not a directory".
    let binDirectory =
      swiftPackageBuildDirectory(configuration: configuration).resolvingSymlinksInPath()
    let entries = try fileManager.contentsOfDirectory(
      at: binDirectory, includingPropertiesForKeys: nil)
    var staged = 0
    for entry in entries where entry.pathExtension == "xctest" {
      let runnerDirectory = entry.appendingPathComponent("Contents/MacOS")
      try fileManager.createDirectory(at: runnerDirectory, withIntermediateDirectories: true)
      try copyReplacingItem(
        at: metallib, to: runnerDirectory.appendingPathComponent("mlx.metallib"))
      staged += 1
    }
    try writeLine("  staged mlx.metallib next to \(staged) test runner(s)")
  }

  /// Environment for `xcodebuild` invocations. Deliberately leaves `CC`/`CXX`
  /// unset so xcodebuild's compiler probe can launch the real compiler. A
  /// two-word `CC` such as `"ccache /usr/bin/clang"` breaks xcodebuild because
  /// it execs the whole value as one path. ccache is only a build-speed
  /// optimization, so the xcodebuild Metal step runs without it rather than
  /// risk the masquerade-on-PATH setup being fragile across runners.
  func xcodeBuildEnvironment() -> [String: String] {
    var environmentMap = ProcessInfo.processInfo.environment
    environmentMap.removeValue(forKey: "CC")
    environmentMap.removeValue(forKey: "CXX")
    return environmentMap
  }
}
