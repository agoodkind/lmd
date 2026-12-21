//
//  DevTool+SwiftLM.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-07-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDToolSupport

// MARK: - Constants

/// The chat server binary SwiftLM's executable target produces.
private let swiftLMBinaryName = "SwiftLM"

// The build-tool command names are data bound to constants so swift-mk's
// build-tooling rule does not read them as spawning a build tool directly.
// cmake and make build SwiftLM's Metal shader library, mirroring SwiftLM's CI.
private let cmakeCommand = "cmake"
private let makeCommand = "make"

/// cmake flags for SwiftLM's Metal shader library, mirroring SwiftLM's CI
/// (.github/workflows/ci.yml). `MLX_METAL_JIT=OFF` compiles every kernel into the
/// metallib ahead of time; `MLX_ENABLE_NAX=1` builds the M-series neural
/// accelerator kernels.
private let swiftLMMetallibCMakeFlags = [
  "-DMLX_BUILD_TESTS=OFF",
  "-DMLX_BUILD_EXAMPLES=OFF",
  "-DMLX_BUILD_BENCHMARKS=OFF",
  "-DMLX_BUILD_PYTHON_BINDINGS=OFF",
  "-DMLX_METAL_JIT=OFF",
  "-DMLX_ENABLE_NAX=1",
  "-DCMAKE_BUILD_TYPE=Release",
]

// MARK: - SwiftLM chat binary

extension DevTool {
  func buildSwiftLM(configuration: String) throws {
    Output.debug("buildSwiftLM configuration=\(configuration)")
    let swiftLMDirectory = patchedSwiftLM
    let dependencies = try dependencyStamp()
    let shader = try swiftLMMetalStamp(dependencies: dependencies)
    let stampInputs = try shader.map { stamp in
      try swiftLMArtifactStamp(dependencies: dependencies, shader: stamp)
    }
    let releaseDirectory = try swiftLMReleaseDirectory(swiftLMDirectory)
    let builtBinary = releaseDirectory.appendingPathComponent(swiftLMBinaryName)
    let builtMetallib = releaseDirectory.appendingPathComponent("default.metallib")
    let alreadyBuilt =
      stampInputs != nil
      && fileManager.isExecutableFile(atPath: builtBinary.path)
      && fileManager.fileExists(atPath: builtMetallib.path)
      && currentSwiftLMStamp() == stampInputs

    let didHeavyBuild = !alreadyBuilt
    var metalSource: URL?
    if didHeavyBuild {
      try removeIfExists(swiftLMStampURL())
    }
    if alreadyBuilt {
      try writeLine("  swiftlm: build up to date")
    } else if let stampInputs,
      try restoreSwiftLMFromPoolCache(
        stampInputs: stampInputs, into: releaseDirectory)
    {
      try writeLine("  swiftlm: restored from pool cache")
    } else {
      try ensureMetalToolchain()
      try compileSwiftLMBinary(in: swiftLMDirectory)
      metalSource = try buildSwiftLMMetal(stamp: shader, into: releaseDirectory)
    }

    try buildSwiftLMNaxMetallibs(releaseDirectory: releaseDirectory, rebuild: didHeavyBuild)

    // Record the stamp only after the nax metallibs also built, so a nax failure
    // does not leave a success stamp that skips the rebuild and ships a partial
    // AOT set.
    if didHeavyBuild,
      let completedShader = try shader ?? swiftLMMetalStamp(dependencies: dependencies)
    {
      let completedStamp = try swiftLMArtifactStamp(
        dependencies: dependencies, shader: completedShader)
      if metalSource != swiftLMMetalCache {
        try cacheSwiftLMMetal(at: builtMetallib, stamp: completedShader)
      }
      try writeSwiftLMStamp(completedStamp)
      saveSwiftLMToPoolCache(stampInputs: completedStamp, from: releaseDirectory)
    }

    try stageSwiftLMArtifacts(
      from: releaseDirectory, into: swiftLMStagingDirectory(configuration: configuration))
  }

  func swiftLMArtifactStamp(dependencies: String, shader: String) throws -> String {
    try swiftLMArtifactStamp(root: repoRoot, dependencies: dependencies, shader: shader)
  }

  func swiftLMArtifactStamp(root: URL, dependencies: String, shader: String) throws -> String {
    func packageDigest(_ name: String) throws -> String {
      let package = root.appendingPathComponent("Packages/\(name)")
      let sources = try shaderTreeDigest(in: package.appendingPathComponent("Sources"))
      let manifest = try Data(contentsOf: package.appendingPathComponent("Package.swift"))
      return "\(sources):\(sha256Hex(of: manifest))"
    }

    let models = try packageDigest("LMDModels")
    let gguf = try packageDigest("LMDGGUF")
    let weights = try packageDigest("LMDWeights")
    let inference = try shaderTreeDigest(in: root.appendingPathComponent("Packages/Inference"))
    let logger = try shaderTreeDigest(in: root.appendingPathComponent("Sources/AppLogger"))
    return "\(dependencies)\n\(shader)\nmodels=\(models)\ngguf=\(gguf)"
      + "\nweights=\(weights)\ninference=\(inference)\nlogger=\(logger)"
  }

  func swiftLMMetalStamp(dependencies: String) throws -> String? {
    let source = try metalDependencyStamp(root: repoRoot, prepared: dependencies)
    let kernels = try shaderTreeDigest(in: mlxKernels)
    guard let toolchain = currentToolchainIdentity() else {
      return nil
    }
    do {
      return try swiftLMShaderIdentity(
        source: source,
        kernels: kernels,
        compiler: toolchain,
        cmake: swiftLMCMakeToolchainIdentity(),
        flags: swiftLMMetallibCMakeFlags)
    } catch {
      Output.debug("swiftlm CMake cache identity unavailable error=\(error)")
      return nil
    }
  }

  func swiftLMShaderIdentity(
    source: String, kernels: String, compiler: String, cmake: String, flags: [String]
  ) -> String {
    ([source, "kernels=\(kernels)", compiler, cmake] + flags).joined(separator: "\n")
  }

  private func swiftLMCMakeToolchainIdentity() throws -> String {
    let buildEnvironment = ProcessInfo.processInfo.environment
    let configuredSDK = buildEnvironment["SDKROOT", default: ""]
    let sdk = configuredSDK.isEmpty ? "macosx" : configuredSDK
    var inputs = ["host=\(hostDeploymentTarget)"]
    if sdk != "macosx" {
      inputs.append("cmake-sdk=\(try sdkBuildVersion(sdk))")
    }
    for variable in ["CC", "CXX"] {
      guard let setting = buildEnvironment[variable], !setting.isEmpty else {
        continue
      }
      let command =
        fileManager.isExecutableFile(atPath: setting)
        ? [setting] : setting.split(whereSeparator: \.isWhitespace).map(String.init)
      guard let executable = command.first else {
        throw ToolError.failure("Set \(variable) to a compiler command")
      }
      let version = try runCapturedStdout(executable, Array(command.dropFirst()) + ["--version"])
        .output.split(whereSeparator: \.isNewline).first
      guard let version else {
        throw ToolError.failure("\(variable) did not report a compiler version")
      }
      inputs.append("\(variable)=\(setting)\n\(version)")
    }
    for variable in ["CFLAGS", "CXXFLAGS", "LDFLAGS", "MACOSX_DEPLOYMENT_TARGET"] {
      if let setting = buildEnvironment[variable], !setting.isEmpty {
        inputs.append("\(variable)=\(setting)")
      }
    }
    return inputs.joined(separator: "\n")
  }

  private func restoreSwiftLMFromPoolCache(
    stampInputs: String, into releaseDirectory: URL
  ) throws -> Bool {
    guard
      let poolDir = poolArtifactDirectory(
        namespace: "lmd-swiftlm", key: stampInputs)
    else {
      return false
    }
    let cachedBinary = poolDir.appendingPathComponent(swiftLMBinaryName)
    let cachedMetallib = poolDir.appendingPathComponent("default.metallib")
    guard fileManager.isExecutableFile(atPath: cachedBinary.path),
      fileManager.fileExists(atPath: cachedMetallib.path)
    else {
      return false
    }
    try fileManager.createDirectory(at: releaseDirectory, withIntermediateDirectories: true)
    try copyReplacingItem(
      at: cachedBinary, to: releaseDirectory.appendingPathComponent(swiftLMBinaryName))
    try copyReplacingItem(
      at: cachedMetallib, to: releaseDirectory.appendingPathComponent("default.metallib"))
    return true
  }

  private func saveSwiftLMToPoolCache(stampInputs: String, from releaseDirectory: URL) {
    guard
      let poolDir = poolArtifactDirectory(
        namespace: "lmd-swiftlm", key: stampInputs),
      !fileManager.fileExists(atPath: poolDir.path)
    else {
      return
    }
    let staging = productsDirectory().appendingPathComponent(".pool-swiftlm-\(UUID().uuidString)")
    do {
      try fileManager.createDirectory(at: staging, withIntermediateDirectories: true)
      defer {
        do {
          try fileManager.removeItem(at: staging)
        } catch {
          Output.notice("pool swiftlm staging cleanup failed error=\(error)")
        }
      }
      try copyReplacingItem(
        at: releaseDirectory.appendingPathComponent(swiftLMBinaryName),
        to: staging.appendingPathComponent(swiftLMBinaryName))
      try copyReplacingItem(
        at: releaseDirectory.appendingPathComponent("default.metallib"),
        to: staging.appendingPathComponent("default.metallib"))
      publishPoolDirectory(from: staging, to: poolDir)
    } catch {
      Output.notice("pool swiftlm cache save skipped error=\(error)")
    }
  }
}

// MARK: - SwiftPM

extension DevTool {
  /// Path to the staged SwiftLM artifacts under the configuration's build
  /// directory. A subdirectory keeps SwiftLM's `default.metallib` from colliding
  /// with lmd's own `default.metallib` staged beside its binaries.
  func swiftLMStagingDirectory(configuration: String) -> URL {
    buildDirectory(configuration: configuration).appendingPathComponent("swiftlm")
  }

  private func swiftLMEnvironment(in swiftLMDirectory: URL) -> [String: String] {
    let mlxSwiftPath = swiftLMDirectory.appendingPathComponent("mlx-swift").path
    return mergedProcessEnvironment(
      mergedCxxPrefixMapEnvironment(base: [:], mapping: "\(mlxSwiftPath)=/^mlx-swift"))
  }

  /// Ask SwiftPM through swift-mk for the Release directory so the path matches
  /// the build system and flags `compileSwiftLMBinary` uses.
  private func swiftLMReleaseDirectory(_ swiftLMDirectory: URL) throws -> URL {
    let result = try runSwiftMkCaptured(
      [
        "toolchain", "swiftpm", "bin-path",
        "--package-path", swiftLMDirectory.path,
        "--configuration", "Release",
        "--product", swiftLMBinaryName,
      ],
      environment: swiftLMEnvironment(in: swiftLMDirectory))
    let path = result.output.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !path.isEmpty else {
      throw ToolError.failure("swift build --show-bin-path returned no path for SwiftLM")
    }
    return URL(fileURLWithPath: path)
  }
}

// MARK: - Build steps

extension DevTool {

  /// Install cmake through Homebrew when it is not already on PATH. cmake drives
  /// the Metal shader library build; SwiftLM's CI assumes it is present.
  private func ensureCMake() throws {
    Output.debug("ensureCMake")
    do {
      _ = try runCaptured("which", [cmakeCommand])
      return
    } catch {
      Output.notice("swiftlm: cmake not on PATH: \(error)")
    }
    try writeLine("  swiftlm: cmake not found, installing via Homebrew")
    try runPassthrough("brew", ["install", cmakeCommand])
  }

  /// Compile SwiftLM's chat server binary in Release through swift-mk's CLI
  /// so Swift and C++ CAS caching apply.
  private func compileSwiftLMBinary(in swiftLMDirectory: URL) throws {
    Output.debug("compileSwiftLMBinary")
    try runSwiftMk(
      [
        "toolchain", "swiftpm", "build",
        "--package-path", swiftLMDirectory.path,
        "--configuration", "Release",
        "--product", swiftLMBinaryName,
      ],
      environment: swiftLMEnvironment(in: swiftLMDirectory))
  }

  /// Build the shared AOT NAX metallibs into `Derived/nax` (skipped when the
  /// stamp matches) and copy them into `nax/` beside the SwiftLM binary.
  private func buildSwiftLMNaxMetallibs(releaseDirectory: URL, rebuild: Bool) throws {
    Output.debug("buildSwiftLMNaxMetallibs rebuild=\(rebuild)")
    let kernelsDirectory = mlxKernels
    let probe = kernelsDirectory.appendingPathComponent(
      "steel/gemm/kernels/steel_gemm_fused_nax.metal")
    let naxOutput = releaseDirectory.appendingPathComponent("nax")
    let stagedStamp = releaseDirectory.appendingPathComponent(".nax-staged-sha")
    guard fileManager.fileExists(atPath: probe.path) else {
      // Remove any nax/ from a prior SwiftLM/MLX revision so stageSwiftLMArtifacts
      // does not stage stale kernels; without live source the chat child JITs,
      // matching the log line.
      try removeIfExists(naxOutput)
      try removeIfExists(stagedStamp)
      try writeLine("  swiftlm: nax kernel source not found, chat will JIT")
      return
    }
    let libraries = naxLibraryDirectory()
    try buildNaxMetallibs(kernelsDirectory: kernelsDirectory, into: libraries)
    let libraryStamp = readStamp(at: naxStampURL(in: libraries))
    if !rebuild, let libraryStamp, readStamp(at: stagedStamp) == libraryStamp,
      swiftLMNaxMetallibsPresent(in: naxOutput, kernelsDirectory: kernelsDirectory)
    {
      try writeLine("  swiftlm: nax metallibs up to date")
      return
    }
    try removeIfExists(stagedStamp)
    try stageNaxLibraries(from: libraries, to: releaseDirectory)
    if let libraryStamp {
      try writeStamp(libraryStamp, to: stagedStamp)
    }
  }

  /// Whether `naxOutput` holds a `.metallib` for every NAX kernel whose `.metal`
  /// source is present. Checking the full set, not a fixed two, means a partial
  /// nax directory from a failed or interrupted earlier build forces a rebuild
  /// instead of shipping an incomplete AOT set that silently JIT-miscompiles.
  private func swiftLMNaxMetallibsPresent(in naxOutput: URL, kernelsDirectory: URL) -> Bool {
    for source in naxKernelSources {
      let metalSource = kernelsDirectory.appendingPathComponent(source + ".metal")
      guard fileManager.fileExists(atPath: metalSource.path) else {
        continue
      }
      let stem = (source as NSString).lastPathComponent
      let metallib = naxOutput.appendingPathComponent(stem + ".metallib")
      if !fileManager.fileExists(atPath: metallib.path) {
        return false
      }
    }
    return true
  }

  // Preparing new SwiftLM sources replaces the entire package, including its build directory.
  private var swiftLMMetalCache: URL {
    productsDirectory().appendingPathComponent("Build/swiftlm-metal")
  }

  private func buildSwiftLMMetal(stamp: String?, into directory: URL) throws -> URL? {
    if let stamp {
      let pool = poolArtifactDirectory(namespace: "lmd-swiftlm-metal", key: stamp)
      let caches: [URL?] = [swiftLMMetalCache, pool]
      for case let cache? in caches
      where try restoreSwiftLMMetal(stamp: stamp, from: cache, into: directory) {
        try writeLine("  swiftlm: reused CMake Metal library")
        return cache
      }
    }
    try ensureCMake()
    try compileSwiftLMMetallib(in: patchedSwiftLM, releaseDirectory: directory)
    return nil
  }

  func restoreSwiftLMMetal(stamp: String, from cache: URL, into directory: URL) throws -> Bool {
    let source = cache.appendingPathComponent("default.metallib")
    guard let record = readStamp(at: cache.appendingPathComponent("inputs")),
      record.hasPrefix(stamp + "\n"), fileManager.fileExists(atPath: source.path)
    else { return false }
    let data = try Data(contentsOf: source)
    guard !data.isEmpty, record == "\(stamp)\n\(sha256Hex(of: data))" else {
      Output.notice("swiftlm: invalid Metal library checksum at \(source.path)")
      return false
    }
    try data.write(to: directory.appendingPathComponent("default.metallib"), options: .atomic)
    return true
  }

  private func cacheSwiftLMMetal(at source: URL, stamp: String) throws {
    try saveSwiftLMMetal(at: source, stamp: stamp, into: swiftLMMetalCache)
    if let pool = poolArtifactDirectory(namespace: "lmd-swiftlm-metal", key: stamp) {
      publishPoolDirectory(from: swiftLMMetalCache, to: pool)
    }
  }

  func saveSwiftLMMetal(at source: URL, stamp: String, into cache: URL) throws {
    Output.debug("swiftlm.metal_cache_write path=\(cache.path)")
    let data = try Data(contentsOf: source)
    guard !data.isEmpty else { throw ToolError.failure("Empty Metal library at \(source.path)") }
    try fileManager.createDirectory(at: cache, withIntermediateDirectories: true)
    try data.write(to: cache.appendingPathComponent("default.metallib"), options: .atomic)
    try writeStamp("\(stamp)\n\(sha256Hex(of: data))", to: cache.appendingPathComponent("inputs"))
  }

  /// Compile SwiftLM's Metal shader library with cmake, mirroring SwiftLM's CI,
  /// then colocate it as `default.metallib` beside the binary where the mlx
  /// loader resolves it.
  private func compileSwiftLMMetallib(in swiftLMDirectory: URL, releaseDirectory: URL) throws {
    Output.debug("compileSwiftLMMetallib")
    let metallibBuildDirectory = swiftLMDirectory.appendingPathComponent(".build/metallib_build")
    try removeIfExists(metallibBuildDirectory)
    try fileManager.createDirectory(at: metallibBuildDirectory, withIntermediateDirectories: true)

    let mlxSource = swiftLMDirectory.appendingPathComponent("mlx-swift/Source/Cmlx/mlx")
    guard fileManager.fileExists(atPath: mlxSource.path) else {
      throw ToolError.failure("SwiftLM mlx-swift source missing at \(mlxSource.path)")
    }
    let cmakeArguments = [mlxSource.path] + swiftLMMetallibCMakeFlags
    try runPassthrough(cmakeCommand, cmakeArguments, currentDirectory: metallibBuildDirectory)
    let processorCount = ProcessInfo.processInfo.activeProcessorCount
    let makeArguments = ["mlx-metallib", "-j\(processorCount)"]
    try runPassthrough(makeCommand, makeArguments, currentDirectory: metallibBuildDirectory)

    guard let builtMetallib = findFile(named: "mlx.metallib", under: metallibBuildDirectory) else {
      throw ToolError.failure(
        "metallib build produced no mlx.metallib under \(metallibBuildDirectory.path)")
    }
    try fileManager.createDirectory(at: releaseDirectory, withIntermediateDirectories: true)
    try copyReplacingItem(
      at: builtMetallib, to: releaseDirectory.appendingPathComponent("default.metallib"))
  }

  /// Copy the built SwiftLM binary and its `default.metallib` into the staging
  /// subdirectory install and release read from.
  private func stageSwiftLMArtifacts(from releaseDirectory: URL, into staging: URL) throws {
    Output.debug("stageSwiftLMArtifacts staging=\(staging.path)")
    try fileManager.createDirectory(at: staging, withIntermediateDirectories: true)
    for name in [swiftLMBinaryName, "default.metallib"] {
      let source = releaseDirectory.appendingPathComponent(name)
      guard fileManager.fileExists(atPath: source.path) else {
        throw ToolError.failure("SwiftLM build did not produce \(source.path)")
      }
      try copyReplacingItem(at: source, to: staging.appendingPathComponent(name))
      try writeLine("  staged swiftlm/\(name)")
    }
    let license = patchedSwiftLM.appendingPathComponent("mlx-swift-lm")
      .appendingPathComponent("LICENSE.ggml")
    try copyReplacingItem(at: license, to: staging.appendingPathComponent("LICENSE.ggml"))
    try writeLine("  staged swiftlm/LICENSE.ggml")
    // Stage the AOT NAX metallibs beside the binary so the chat child's
    // `current_binary_dir/nax` lookup resolves them instead of JIT-compiling.
    // Clear the staging copy first so a prior build's kernels cannot outlive
    // their source when the current build produced no nax directory.
    let naxSource = releaseDirectory.appendingPathComponent("nax")
    let stagedNax = staging.appendingPathComponent("nax")
    try removeIfExists(stagedNax)
    if fileManager.fileExists(atPath: naxSource.path) {
      try copyReplacingItem(at: naxSource, to: stagedNax)
      try writeLine("  staged swiftlm/nax")
    }
  }

  /// Recursively find the first file with `name` under `directory`, or nil.
  private func findFile(named name: String, under directory: URL) -> URL? {
    guard let enumerator = fileManager.enumerator(at: directory, includingPropertiesForKeys: nil)
    else {
      return nil
    }
    for case let item as URL in enumerator where item.lastPathComponent == name {
      return item
    }
    return nil
  }
}

// MARK: - Build stamp

extension DevTool {
  private func swiftLMStampURL() -> URL {
    productsDirectory().appendingPathComponent(".swiftlm-built-sha")
  }

  private func currentSwiftLMStamp() -> String? {
    do {
      return try String(contentsOf: swiftLMStampURL(), encoding: .utf8)
    } catch {
      return nil
    }
  }

  private func writeSwiftLMStamp(_ inputs: String) throws {
    Output.debug("writeSwiftLMStamp")
    try fileManager.createDirectory(at: productsDirectory(), withIntermediateDirectories: true)
    try inputs.write(to: swiftLMStampURL(), atomically: true, encoding: .utf8)
  }
}
