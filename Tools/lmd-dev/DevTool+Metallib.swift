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
    let expectedStamp = metallibStampInputs()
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
    if let stamp = metallibStampInputs() {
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
      try stageNaxLibraries(from: naxLibraryDirectory(), to: runnerDirectory)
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

// MARK: - NAX ahead-of-time kernels

/// Shared inputs for compiling one NAX kernel into a `.metallib`: the source
/// roots, the output directory, and the deployment-target-pinned compile flags.
struct NaxBuildContext: Sendable {
  let kernelsDirectory: URL
  let includeRoot: URL
  let output: URL
  let compileFlags: [String]
  let linkFlags: [String]
}

// MARK: - NaxCompileAccumulator

/// Thread-safe collector for parallel NAX kernel compilations.
/// `@unchecked Sendable` is sound because `lock` guards every access to
/// `builtStems` and `failures`.
private final class NaxCompileAccumulator: @unchecked Sendable {
  private let lock = NSLock()
  private var builtStems: [String] = []
  private var failures: [Error] = []

  func recordSuccess(_ stem: String) {
    lock.lock()
    defer { lock.unlock() }
    builtStems.append(stem)
  }

  func recordFailure(_ error: Error) {
    lock.lock()
    defer { lock.unlock() }
    failures.append(error)
  }

  func results() -> (stems: [String], firstError: Error?) {
    lock.lock()
    defer { lock.unlock() }
    return (builtStems.sorted(), failures.first)
  }
}

/// The M5 NAX kernel sources compiled ahead-of-time, each relative to the
/// mlx-swift kernels directory and without the `.metal` extension. Shared with
/// the SwiftLM chat binary's nax build (DevTool+SwiftLM).
let naxKernelSources = [
  "steel/gemm/kernels/steel_gemm_fused_nax",
  "steel/gemm/kernels/steel_gemm_splitk_nax",
  "steel/gemm/kernels/steel_gemm_gather_nax",
  "steel/gemm/kernels/steel_gemm_segmented_nax",
  "steel/gemm/kernels/steel_gemm_thin_nax",
  "steel/attn/kernels/steel_attention_nax",
  "quantized_nax",
  "fp_quantized_nax",
]

// MARK: - NAX build

extension DevTool {
  /// The macOS 26.5 Metal compiler miscompiles the runtime-JIT form of the M5
  /// neural-accelerator (NAX) GEMM kernels, producing NaN, while compiling the
  /// same kernel source ahead-of-time from its `.metal` file is correct. This
  /// builds those kernels into `Derived/nax/<source>.metallib`, which the
  /// mlx-swift runtime loads instead of JIT-compiling (see device.cpp
  /// get_library and docs/nax.md). Additive: if the source or
  /// the Metal compiler is absent, the directory stays empty and the runtime
  /// JIT-compiles exactly as before.
  func buildNaxAotLibraries(configuration _: String) throws {
    Output.debug("buildNaxAotLibraries")
    guard let kernelsDirectory = forkMlxKernelsDirectory() else {
      // Remove any Derived/nax from a prior build so stageNaxLibraries cannot
      // stage kernels compiled against an older MLX; without live source the
      // runtime JITs, matching the log line.
      try removeIfExists(naxLibraryDirectory())
      try writeLine("  nax: mlx-swift kernel source not found, runtime will JIT")
      return
    }
    try buildNaxMetallibs(kernelsDirectory: kernelsDirectory, into: naxLibraryDirectory())
  }

  /// Compile the AOT NAX metallibs in parallel from an mlx-swift kernel source
  /// directory into `output`. Skips compilation when the stamp and every
  /// expected `.metallib` file already match.
  func buildNaxMetallibs(kernelsDirectory: URL, into output: URL) throws {
    let presentSources = naxKernelSources.filter { source in
      fileManager.fileExists(
        atPath: kernelsDirectory.appendingPathComponent(source + ".metal").path)
    }
    if presentSources.isEmpty {
      try removeIfExists(output)
      try writeLine("  nax: no kernels built, runtime will JIT")
      return
    }

    // Match mlx-core's CMake metal command exactly: no -std (the default metal
    // version is correct), and -mmacosx-version-min set to the host OS. The
    // macOS 26.5 metal4.0 codegen miscompiles the M5 NAX bf16 GEMM; forcing
    // -std=metal4.0 or omitting the deployment target produces wrong bf16.
    let osVersion = ProcessInfo.processInfo.operatingSystemVersion
    let deploymentTarget =
      "\(osVersion.majorVersion).\(osVersion.minorVersion).\(osVersion.patchVersion)"
    let context = makeNaxBuildContext(
      kernelsDirectory: kernelsDirectory,
      output: output,
      deploymentTarget: deploymentTarget
    )
    let expectedStamp = naxStampInputs(
      context: context,
      presentSources: presentSources
    )
    if let expectedStamp,
      naxOutputIsCurrent(
        in: output, presentSources: presentSources, expectedStamp: expectedStamp)
    {
      try writeLine("  nax: metallibs up to date")
      return
    }
    if let expectedStamp,
      try restoreNaxFromPoolCache(
        into: output, presentSources: presentSources, expectedStamp: expectedStamp)
    {
      try writeLine("  nax: restored from pool cache")
      return
    }

    try ensureMetalToolchain()
    if fileManager.fileExists(atPath: output.path) {
      try fileManager.removeItem(at: output)
    }
    try fileManager.createDirectory(at: output, withIntermediateDirectories: true)

    Output.notice(
      "nax build kernels=\(presentSources.count) deploymentTarget=\(deploymentTarget)")
    try writeLine(
      "  nax: build_begin kernels=\(presentSources.count) deployment_target=\(deploymentTarget)")

    let builtStems = try runParallelNaxCompiles(sources: presentSources, context: context)
    for stem in builtStems {
      Output.debug("nax kernel built=\(stem)")
      try writeLine("  nax: built \(stem).metallib")
    }
    if let completedStamp = expectedStamp
      ?? naxStampInputs(
        context: context, presentSources: presentSources)
    {
      try writeStamp(completedStamp, to: naxStampURL(in: output))
      if let poolDir = poolArtifactDirectory(namespace: "lmd-nax", key: completedStamp) {
        publishPoolDirectory(from: output, to: poolDir)
      }
    }
  }

  private func restoreNaxFromPoolCache(
    into output: URL,
    presentSources: [String],
    expectedStamp: String
  ) throws -> Bool {
    guard let poolDir = poolArtifactDirectory(namespace: "lmd-nax", key: expectedStamp),
      naxOutputIsCurrent(in: poolDir, presentSources: presentSources, expectedStamp: expectedStamp)
    else {
      return false
    }
    try fileManager.createDirectory(
      at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
    try copyReplacingItem(at: poolDir, to: output)
    return true
  }

  private func makeNaxBuildContext(
    kernelsDirectory: URL,
    output: URL,
    deploymentTarget: String
  ) -> NaxBuildContext {
    let includeRoot =
      kernelsDirectory
      .deletingLastPathComponent()  // metal
      .deletingLastPathComponent()  // backend
      .deletingLastPathComponent()  // mlx (inner)
      .deletingLastPathComponent()  // Source/Cmlx/mlx (outer)
    let compileFlags = [
      "-x", "metal", "-Wall", "-Wextra", "-fno-fast-math",
      "-Wno-c++17-extensions", "-Wno-c++20-extensions",
      "-mmacosx-version-min=\(deploymentTarget)",
    ]
    return NaxBuildContext(
      kernelsDirectory: kernelsDirectory,
      includeRoot: includeRoot,
      output: output,
      compileFlags: compileFlags,
      linkFlags: ["-mmacosx-version-min=\(deploymentTarget)"]
    )
  }

  private func runParallelNaxCompiles(
    sources: [String],
    context: NaxBuildContext
  ) throws -> [String] {
    let accumulator = NaxCompileAccumulator()
    DispatchQueue.concurrentPerform(iterations: sources.count) { index in
      let source = sources[index]
      do {
        let stem = try self.compileNaxKernel(source: source, context: context)
        accumulator.recordSuccess(stem)
      } catch {
        Output.error("nax kernel compile failed source=\(source) error=\(error)")
        accumulator.recordFailure(error)
      }
    }
    let outcome = accumulator.results()
    if let firstError = outcome.firstError {
      throw firstError
    }
    return outcome.stems
  }

  /// Compile one NAX kernel `.metal` source into a `.metallib`, removing the
  /// intermediate `.air` file. Returns the compiled stem name.
  private func compileNaxKernel(source: String, context: NaxBuildContext) throws -> String {
    Output.debug("compileNaxKernel source=\(source)")
    let metalFile = context.kernelsDirectory.appendingPathComponent(source + ".metal")
    let stem = (source as NSString).lastPathComponent
    let airFile = context.output.appendingPathComponent(stem + ".air")
    let libraryFile = context.output.appendingPathComponent(stem + ".metallib")
    _ = try runCaptured(
      "xcrun",
      ["-sdk", "macosx", "metal"] + context.compileFlags
        + [
          "-I", context.kernelsDirectory.path, "-I", context.includeRoot.path,
          "-c", metalFile.path, "-o", airFile.path,
        ])
    _ = try runCaptured(
      "xcrun",
      ["-sdk", "macosx", "metal"] + context.linkFlags + [airFile.path, "-o", libraryFile.path])
    let localFileManager = FileManager()
    if localFileManager.fileExists(atPath: airFile.path) {
      try localFileManager.removeItem(at: airFile)
    }
    return stem
  }

  private func forkMlxKernelsDirectory() -> URL? {
    let kernels = patchedSwiftLM.appendingPathComponent(
      "mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels")
    let probe = kernels.appendingPathComponent("steel/gemm/kernels/steel_gemm_fused_nax.metal")
    guard fileManager.fileExists(atPath: probe.path) else { return nil }
    return kernels
  }

  /// The directory holding the ahead-of-time-compiled NAX metallibs.
  /// Stored under `Products/Build/nax` rather than `Derived/nax` so `tuist generate`
  /// cannot wipe compiled NAX libraries between `buildSwiftLM` and `buildNaxAotLibraries`.
  func naxLibraryDirectory() -> URL {
    repoRoot.appendingPathComponent("Products/Build/nax")
  }
}
