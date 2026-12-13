//
//  DevTool+Build.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-10.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDToolSupport

// MARK: - Build

extension DevTool {
  /// Build every product binary plus the MLX Metal shader library.
  ///
  /// The build is split across two systems because neither alone produces a
  /// usable artifact on macOS:
  ///
  /// - SwiftPM (`swift build`) links `swift-nio` with the resilient layout
  ///   the Swift runtime expects, but cannot compile `.metal` shaders.
  /// - xcodebuild (via Tuist) compiles `.metal` into `default.metallib`, but
  ///   the resulting executables link `swift-nio`'s `ManagedAtomic<Bool>`
  ///   without the required type metadata. The first socket allocation
  ///   inside `BaseSocketChannel.init(...)` then crashes with
  ///   `EXC_BAD_ACCESS` in `swift_allocObject`.
  ///
  /// Upstream context:
  /// - https://github.com/ml-explore/mlx-swift/issues/345 (metallib packaging)
  /// - https://github.com/ml-explore/mlx-swift/issues/36 (SwiftPM cannot compile Metal)
  /// - https://github.com/vapor/vapor/issues/3369 (Tuist/swift-nio linkage bug)
  ///
  /// `stageBuildArtifacts` collects outputs from both systems into a single
  /// staging directory under `Products/Build/<configuration>/`. `install`
  /// reads exclusively from that staging directory and does not need to know
  /// about either build system.
  func build(configuration: String) throws {
    let isRelease = configuration.lowercased() == "release"
    if isRelease {
      try removeIfExists(releaseBuildStampURL())
    }
    try buildSwiftLM(configuration: configuration)
    try buildSwiftPackage(configuration: configuration)
    try buildMetallib(configuration: configuration)
    try buildNaxAotLibraries(configuration: configuration)
    try stageBuildArtifacts(products: productBinaries, configuration: configuration)
    if isRelease, let stamp = currentReleaseBuildStamp() {
      try writeStamp(stamp, to: releaseBuildStampURL())
    }
  }

  func mergedProcessEnvironment(_ overrides: [String: String]) -> [String: String] {
    var merged = ProcessInfo.processInfo.environment
    for (key, value) in overrides {
      merged[key] = value
    }
    return merged
  }

  private func swiftPackageEnvironment(extra: [String: String] = [:]) -> [String: String] {
    let mlxCheckoutPath = patchedSwiftLM.appendingPathComponent("mlx-swift").path
    let overrides = mergedCxxPrefixMapEnvironment(
      base: extra,
      mapping: "\(mlxCheckoutPath)=/^mlx-swift"
    )
    return mergedProcessEnvironment(overrides)
  }

  /// Append one `old=new` C++ CAS prefix mapping to `SWIFT_MK_SWIFTPM_CXX_PREFIX_MAPS`
  /// without discarding any mappings already set in `base` or the process environment.
  func mergedCxxPrefixMapEnvironment(
    base: [String: String],
    mapping: String
  ) -> [String: String] {
    var merged = base
    let existing =
      base["SWIFT_MK_SWIFTPM_CXX_PREFIX_MAPS"]
      ?? ProcessInfo.processInfo.environment["SWIFT_MK_SWIFTPM_CXX_PREFIX_MAPS"]
      ?? ""
    let trimmedExisting = existing.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmedExisting.isEmpty {
      merged["SWIFT_MK_SWIFTPM_CXX_PREFIX_MAPS"] = mapping
    } else {
      merged["SWIFT_MK_SWIFTPM_CXX_PREFIX_MAPS"] = "\(mapping)\n\(trimmedExisting)"
    }
    return merged
  }

  /// Build a single product binary plus the metallib. Used by smoke targets
  /// that only need `lmd-serve`. Same hybrid rationale as `build`.
  func buildProduct(_ product: String, configuration: String) throws {
    try buildSwiftPackageProduct(product, configuration: configuration)
    try buildMetallib(configuration: configuration)
    try buildNaxAotLibraries(configuration: configuration)
    try stageBuildArtifacts(products: [product], configuration: configuration)
  }

  /// SwiftPM build of every product. Outputs land at
  /// `.build/<configuration>/<product>` (configuration is lower-cased per
  /// SwiftPM's convention: `debug`, `release`).
  func buildSwiftPackage(configuration: String) throws {
    Output.debug("buildSwiftPackage configuration=\(configuration)")
    var arguments = ["toolchain", "swiftpm", "build", "--configuration", configuration]
    if let tag = environment.values["RELEASE_TAG"] {
      arguments += try releaseVersionArguments(tag: tag, directory: productsDirectory())
    }
    try runSwiftMk(
      arguments,
      environment: swiftPackageEnvironment())
  }

  func releaseVersionArguments(tag: String, directory: URL) throws -> [String] {
    guard !tag.isEmpty else { throw ToolError.failure("RELEASE_TAG cannot be empty") }
    Output.debug("releaseVersionArguments tag=\(tag)")
    // SwiftPM tracks the linker arguments, so a new tag needs a distinct input path.
    let digest = sha256Hex(of: Data(tag.utf8))
    let plist = directory.appendingPathComponent("version-\(digest).plist")
    let data = try PropertyListSerialization.data(
      fromPropertyList: ["LMDReleaseTag": tag], format: .xml, options: 0)
    try data.write(to: plist, options: .atomic)
    return [
      "--", "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist",
      "-Xlinker", plist.path,
    ]
  }

  /// SwiftPM build of one product. Faster than `buildSwiftPackage` when the
  /// caller only needs a single binary.
  func buildSwiftPackageProduct(_ product: String, configuration: String) throws {
    Output.debug("buildSwiftPackageProduct product=\(product) configuration=\(configuration)")
    try runSwiftMk(
      [
        "toolchain", "swiftpm", "build",
        "--configuration", configuration,
        "--product", product,
      ],
      environment: swiftPackageEnvironment())
  }

  /// Copy SwiftPM binaries and the Xcode-built metallib into the single
  /// staging directory at `Products/Build/<configuration>/`.
  ///
  /// Both halves of the hybrid build write here so `install` can read from
  /// one location. Throws if SwiftPM did not produce an expected binary.
  /// The failure message names the missing path so the operator can run
  /// `swift build` standalone to surface the underlying compile error.
  func stageBuildArtifacts(products: [String], configuration: String) throws {
    Output.debug("stageBuildArtifacts configuration=\(configuration)")
    let staging = buildDirectory(configuration: configuration)
    try fileManager.createDirectory(at: staging, withIntermediateDirectories: true)
    let swiftBuild = swiftPackageBuildDirectory(configuration: configuration)
    for product in products {
      let source = swiftBuild.appendingPathComponent(product)
      guard fileManager.isExecutableFile(atPath: source.path) else {
        throw ToolError.failure("SwiftPM did not produce \(source.path)")
      }
      try copyReplacingItem(at: source, to: staging.appendingPathComponent(product))
      try writeLine("  staged \(product)")
    }
    try stageCompatibilityLinks(in: staging)
    try stageRuntimeResources(for: configuration)
  }
}

// MARK: - Test

extension DevTool {
  private func runSwiftPackageTests(
    configuration: String,
    filter: String?,
    extraEnvironment: [String: String]
  ) throws {
    let env = swiftPackageEnvironment(extra: extraEnvironment)
    try runSwiftMk(
      ["toolchain", "swiftpm", "build", "--configuration", configuration, "--", "--build-tests"],
      environment: env)
    try buildNaxAotLibraries(configuration: configuration)
    try stageMetallibForSwiftTest(configuration: configuration)
    var testArguments = [
      "toolchain", "swiftpm", "test",
      "--configuration", configuration,
      "--skip-build",
    ]
    if let filter {
      testArguments.append(contentsOf: ["--filter", filter])
    }
    try runSwiftMk(testArguments, environment: env)
  }

  func test() throws {
    Output.debug("test")
    let testFilter = ProcessInfo.processInfo.environment["LMD_TEST_FILTER"]?
      .trimmingCharacters(in: .whitespacesAndNewlines)
    if let testFilter, testFilter.isEmpty {
      throw ToolError.failure("LMD_TEST_FILTER must contain a test name or pattern.")
    }
    let configuration = "Debug"
    try buildMetallib(configuration: configuration)
    try runSwiftPackageTests(
      configuration: configuration,
      filter: testFilter,
      extraEnvironment: ["LMD_BINARY_DIR": releaseBuildDirectory().path])
  }

  func testIntegration() throws {
    Output.debug("testIntegration")
    let configuration = "Debug"
    try build(configuration: configuration)
    try testDaemonUp()
    defer { teardownTestDaemonAfterIntegration() }
    let environment: [String: String] = [
      "LMD_BINARY_DIR": releaseBuildDirectory().path,
      "LMD_INTEGRATION": "1",
      "LMD_XPC_USE_LAUNCHD_DAEMON": "1",
      "LMD_CONTROL_SERVICE": "io.goodkind.lmd.control.test",
      "LMD_TEST_BASE_URL": "http://localhost:5401",
    ]
    try runSwiftPackageTests(
      configuration: configuration,
      filter:
        "IntegrationTests.(EmbeddingsRouteTests|XPCBrokerTests|HostSpawnTests|PDFChatTests|EngineRoutesTests)",
      extraEnvironment: environment)
  }

  /// Best-effort teardown of the isolated test daemon after the integration run,
  /// logging rather than throwing so the integration result is what surfaces.
  private func teardownTestDaemonAfterIntegration() {
    do {
      try testDaemonDown()
    } catch {
      Output.warning("test daemon teardown failed error=\(error)")
    }
  }

  func snapshotUpdate() throws {
    Output.debug("snapshotUpdate")
    let configuration = "Debug"
    try buildMetallib(configuration: configuration)
    try runSwiftPackageTests(
      configuration: configuration,
      filter: "SwiftLMTUITests",
      extraEnvironment: [
        "LMD_BINARY_DIR": releaseBuildDirectory().path,
        "SNAPSHOT_UPDATE": "1",
      ])
  }
}

// MARK: - Install

extension DevTool {
  func clean() throws {
    for path in [
      ".build",
      "Derived",
      "LMD.xcodeproj",
      "LMD.xcworkspace",
      "lmd.xcodeproj",
      "lmd.xcworkspace",
      "Tuist/.build",
      "Tools/.build-quantize",
      "Products/Build",
      "Products/Patched",
      "Products/.swiftlm-built-sha",
    ] {
      try removeIfExists(repoRoot.appendingPathComponent(path))
    }
  }

  func install(configuration: String) throws {
    Output.debug("install configuration=\(configuration)")
    try build(configuration: configuration)
    let sourceDirectory = buildDirectory(configuration: configuration)
    let binDirectory = prefixDirectory().appendingPathComponent("bin")
    try fileManager.createDirectory(at: binDirectory, withIntermediateDirectories: true)

    for binary in productBinaries {
      let source = sourceDirectory.appendingPathComponent(binary)
      let destination = binDirectory.appendingPathComponent(binary)
      try copyReplacingItem(at: source, to: destination)
      try writeLine("  installed \(destination.path)")
    }
    try stageCompatibilityLinks(in: binDirectory)

    try copyRuntimeResources(from: sourceDirectory, to: binDirectory)

    // Bundle the SwiftLM chat binary and its metallib into a swiftlm/ subdirectory
    // so its default.metallib does not collide with lmd's own beside the binaries.
    try installSwiftLM(from: sourceDirectory, to: binDirectory)

    let agentDirectory = homeDirectory().appendingPathComponent("Library/LaunchAgents")
    try fileManager.createDirectory(at: agentDirectory, withIntermediateDirectories: true)
    let templateURL = repoRoot.appendingPathComponent("deploy/io.goodkind.lmd.serve.plist.example")
    let template = try String(contentsOf: templateURL, encoding: .utf8)
    let servePath = binDirectory.appendingPathComponent("lmd-serve").path
    let rendered =
      template
      .replacingOccurrences(of: "{{LMD_SERVE_PATH}}", with: servePath)
    try rendered.write(to: agentPlistURL(), atomically: true, encoding: .utf8)
    try writeLine("  wrote \(agentPlistURL().path)")
    try startServe()
  }

  /// Install SwiftLM and its Metal library beside the broker.
  func installSwiftLM(from sourceDirectory: URL, to binDirectory: URL) throws {
    Output.debug("installSwiftLM")
    let staged = sourceDirectory.appendingPathComponent("swiftlm")
    guard fileManager.fileExists(atPath: staged.path) else {
      throw ToolError.failure("SwiftLM was not staged at \(staged.path); run build first")
    }
    let destination = binDirectory.appendingPathComponent("swiftlm")
    try copyReplacingItem(at: staged, to: destination)
    let binary = destination.appendingPathComponent("SwiftLM")
    try writeLine("  installed \(binary.path)")
  }

  func uninstall() throws {
    Output.debug("uninstall")
    do {
      try stopServe()
    } catch {
      Output.warning("uninstall stopServe failed error=\(error)")
    }
    try removeIfExists(agentPlistURL())

    let binDirectory = prefixDirectory().appendingPathComponent("bin")
    try removeIfExists(binDirectory.appendingPathComponent("swiftlm"))
    for binary in productBinaries + Array(compatibilityCommandLinks.keys) {
      let path = binDirectory.appendingPathComponent(binary)
      if fileManager.fileExists(atPath: path.path) {
        try fileManager.removeItem(at: path)
        try writeLine("  removed \(path.path)")
      }
    }
    for resourceName in [
      "mlx.metallib", "default.metallib", "mlx-swift_Cmlx.bundle", "nax", "pdf.sb",
    ] {
      let path = binDirectory.appendingPathComponent(resourceName)
      if fileManager.fileExists(atPath: path.path) {
        try fileManager.removeItem(at: path)
        try writeLine("  removed \(path.path)")
      }
    }
  }

  func runBuiltBinary(_ name: String) throws {
    try build(configuration: "Release")
    try runPassthrough(releaseBuildDirectory().appendingPathComponent(name).path, [])
  }

  func runBuiltCommand(_ arguments: [String]) throws {
    try build(configuration: "Release")
    try runPassthrough(releaseBuildDirectory().appendingPathComponent("lmd").path, arguments)
  }
}

// MARK: - Runtime resources

extension DevTool {
  func stageRuntimeResources(for configuration: String) throws {
    Output.debug("stageRuntimeResources configuration=\(configuration)")
    let destination = buildDirectory(configuration: configuration)
    try copyReplacingItem(
      at: repoRoot.appendingPathComponent("deploy/pdf.sb"),
      to: destination.appendingPathComponent("pdf.sb"))
    let resourceNames = ["mlx.metallib", "default.metallib", "mlx-swift_Cmlx.bundle"]
    var copied = Set<String>()
    for searchRoot in runtimeResourceSearchRoots(configuration: configuration) {
      guard fileManager.fileExists(atPath: searchRoot.path) else {
        continue
      }
      guard let enumerator = fileManager.enumerator(at: searchRoot, includingPropertiesForKeys: nil)
      else {
        continue
      }
      for case let item as URL in enumerator {
        guard resourceNames.contains(item.lastPathComponent) else {
          continue
        }
        guard !copied.contains(item.lastPathComponent) else {
          continue
        }
        try copyReplacingItem(
          at: item, to: destination.appendingPathComponent(item.lastPathComponent))
        copied.insert(item.lastPathComponent)
        try writeLine("  staged \(item.lastPathComponent)")
      }
    }
    try stageNaxLibraries(from: naxLibraryDirectory(), to: destination)
  }

  /// Copy the ahead-of-time-compiled NAX metallibs from `sourceNaxDirectory` into
  /// `<destinationParent>/nax/`, beside the binary or bundle that resolves them
  /// via `current_binary_dir()/nax`. No-op when no NAX libraries are present.
  func stageNaxLibraries(from sourceNaxDirectory: URL, to destinationParent: URL) throws {
    Output.debug("stageNaxLibraries source=\(sourceNaxDirectory.path)")
    // Clear the destination first so a prior build's kernels never outlive a
    // build that produced fewer or no nax metallibs.
    let destination = destinationParent.appendingPathComponent("nax")
    try removeIfExists(destination)
    guard fileManager.fileExists(atPath: sourceNaxDirectory.path) else {
      return
    }
    let entries = try fileManager.contentsOfDirectory(
      at: sourceNaxDirectory, includingPropertiesForKeys: nil)
    let metallibs = entries.filter { $0.pathExtension == "metallib" }
    guard !metallibs.isEmpty else {
      return
    }
    try fileManager.createDirectory(at: destination, withIntermediateDirectories: true)
    for library in metallibs {
      try copyReplacingItem(
        at: library, to: destination.appendingPathComponent(library.lastPathComponent))
    }
    try writeLine("  staged nax/ (\(metallibs.count) metallib) -> \(destination.path)")
  }

  private func runtimeResourceSearchRoots(configuration: String) -> [URL] {
    let derivedProducts = derivedProductsDirectory(configuration: configuration)
    let derived = repoRoot.appendingPathComponent("Derived")
    let xcodeDerived = homeDirectory().appendingPathComponent("Library/Developer/Xcode/DerivedData")
    return [derivedProducts, derived, xcodeDerived]
  }

  func copyRuntimeResources(from sourceDirectory: URL, to destinationDirectory: URL) throws {
    Output.debug("copyRuntimeResources source=\(sourceDirectory.path)")
    try copyReplacingItem(
      at: sourceDirectory.appendingPathComponent("pdf.sb"),
      to: destinationDirectory.appendingPathComponent("pdf.sb"))
    for resourceName in ["mlx.metallib", "default.metallib", "mlx-swift_Cmlx.bundle"] {
      let source = sourceDirectory.appendingPathComponent(resourceName)
      if fileManager.fileExists(atPath: source.path) {
        try copyReplacingItem(
          at: source, to: destinationDirectory.appendingPathComponent(resourceName))
        try writeLine(
          "  installed \(destinationDirectory.appendingPathComponent(resourceName).path)")
      }
    }
    try stageNaxLibraries(
      from: sourceDirectory.appendingPathComponent("nax"), to: destinationDirectory)
  }
}
