#!/usr/bin/env swift
//
//  main.swift
//  prepare-sources
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation

// SwiftPM resolves Tools/Package.swift against the root LMD package, which
// depends on the local patched packages under Products/Patched/SwiftLM. This
// script uses only the Swift standard toolchain so Make can prepare those local
// packages before SwiftPM resolves the development tool package graph.
#if canImport(CryptoKit)
  import CryptoKit
#endif

struct Catalog: Decodable {
  struct Patch: Decodable {
    let path: String
    let sha256: String
    let expectedTree: String
  }

  struct Profile: Decodable {
    let name: String
    let patch: Patch
  }

  struct Submodule: Decodable {
    let path: String
    let upstreamRepository: String
    let upstreamCommit: String
    let archiveSha256: String
  }

  struct Source: Decodable {
    let upstreamRepository: String
    let upstreamCommit: String
    let archiveSha256: String
    let archiveGitlinks: [String: String]
    let archiveSubmodules: [Submodule]?
    let patches: [Patch]
    let profiles: [Profile]
    let buildProfile: String?
    let buildPatch: Patch?
    // The tree after running mlx-swift's kernel generator on the patched sources.
    let generatedTree: String?
  }

  let sources: [Source]
  // Only the original three dependencies have fork revisions for comparison.
  let archiveOnly: [Source]
}

// MARK: - Failure

struct Failure: Error, CustomStringConvertible {
  let description: String

  init(_ message: String) { description = message }
}

// MARK: - Output

enum Output {
  static func info(_ message: String) {
    FileHandle.standardOutput.write(Data((message + "\n").utf8))
  }

  static func error(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
  }
}

let files = FileManager.default
let root = URL(fileURLWithPath: files.currentDirectoryPath)
let patches = root.appendingPathComponent("patches")
let products = root.appendingPathComponent("Products")
let cache = resolveArchiveCacheDirectory()
let destination = products.appendingPathComponent("Patched")

func resolveArchiveCacheDirectory() -> URL {
  if let poolRoot = ProcessInfo.processInfo.environment["SWIFT_MK_POOL_CACHE_ROOT"]?
    .trimmingCharacters(in: .whitespacesAndNewlines),
    !poolRoot.isEmpty
  {
    var isDirectory: ObjCBool = false
    if files.fileExists(atPath: poolRoot, isDirectory: &isDirectory), isDirectory.boolValue {
      return URL(fileURLWithPath: poolRoot).appendingPathComponent("lmd-archives")
    }
  }
  return products.appendingPathComponent("Archives")
}

@discardableResult
func run(_ tool: String, _ arguments: [String], in directory: URL = root) throws -> String {
  let task = Process()
  task.executableURL = URL(fileURLWithPath: "/usr/bin/env")
  task.arguments = [tool] + arguments
  task.currentDirectoryURL = directory
  if tool == "git" {
    var environment = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("GIT_") }
    environment["GIT_CONFIG_NOSYSTEM"] = "1"
    environment["GIT_CONFIG_GLOBAL"] = "/dev/null"
    task.environment = environment
  }
  let pipe = Pipe()
  task.standardOutput = pipe
  let finished = DispatchSemaphore(value: 0)
  task.terminationHandler = { _ in finished.signal() }
  try task.run()
  let data = pipe.fileHandleForReading.readDataToEndOfFile()
  finished.wait()
  guard task.terminationStatus == 0 else {
    Output.error("dependency.command_failed tool=\(tool) status=\(task.terminationStatus)")
    throw Failure("\(tool) \(arguments.joined(separator: " ")) failed in \(directory.path)")
  }
  guard let output = String(data: data, encoding: .utf8) else {
    throw Failure("\(tool) returned invalid UTF-8.")
  }
  return output.trimmingCharacters(in: .whitespacesAndNewlines)
}

func digest(_ file: URL) throws -> String {
  #if canImport(CryptoKit)
    let bytes = try Data(contentsOf: file, options: .mappedIfSafe)
    return SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
  #else
    let output = try run("sha256sum", [file.path])
    let hexLength = 64
    return String(output.prefix(hexLength))
  #endif
}

func verify(_ file: URL, _ expected: String) throws {
  guard try digest(file) == expected else { throw Failure("SHA-256 mismatch for \(file.path)") }
}

func archive(repository: String, commit: String, sha256: String, scratch: URL) throws -> URL {
  let file = cache.appendingPathComponent("\(commit).tar.gz")
  if files.fileExists(atPath: file.path) {
    try verify(file, sha256)
    return file
  }
  Output.info("dependency.download repository=\(repository) commit=\(commit)")
  let download = scratch.appendingPathComponent(file.lastPathComponent)
  let url = "https://codeload.github.com/\(repository)/tar.gz/\(commit)"
  let options = ["--fail", "--silent", "--show-error", "--retry", "2"]
  try run("curl", options + ["--output", download.path, url])
  try verify(download, sha256)
  let staged = cache.appendingPathComponent("\(commit).tar.gz.\(UUID().uuidString).tmp")
  try files.copyItem(at: download, to: staged)
  do {
    try files.moveItem(at: staged, to: file)
  } catch {
    do {
      try files.removeItem(at: staged)
    } catch {
      Output.error("dependency.cleanup_failed path=\(staged.path) error=\(error)")
    }
    if files.fileExists(atPath: file.path) {
      try verify(file, sha256)
      return file
    }
    throw error
  }
  return file
}

func replay(
  _ source: Catalog.Source, series: [Catalog.Patch], scratch: URL, output: URL
) throws {
  let input = try archive(
    repository: source.upstreamRepository,
    commit: source.upstreamCommit,
    sha256: source.archiveSha256,
    scratch: scratch)
  let directory = scratch.appendingPathComponent(source.upstreamCommit)
  try files.createDirectory(at: directory, withIntermediateDirectories: false)
  try run("tar", ["-xzf", input.path, "--strip-components=1"], in: directory)
  for submodule in source.archiveSubmodules ?? [] {
    let submoduleArchive = try archive(
      repository: submodule.upstreamRepository,
      commit: submodule.upstreamCommit,
      sha256: submodule.archiveSha256,
      scratch: scratch)
    let submoduleDirectory = directory.appendingPathComponent(submodule.path)
    try files.createDirectory(at: submoduleDirectory, withIntermediateDirectories: true)
    try run("tar", ["-xzf", submoduleArchive.path, "--strip-components=1"], in: submoduleDirectory)
  }
  try run("git", ["init", "--quiet", "--object-format=sha1"], in: directory)
  try run("git", ["add", "--force", "--all"], in: directory)
  // GitHub source archives omit submodule commit entries. Restore each recorded
  // gitlink in the temporary Git index before applying patches that modify or
  // replace those submodule paths.
  for (path, commit) in source.archiveGitlinks {
    try run(
      "git", ["update-index", "--add", "--cacheinfo", "160000,\(commit),\(path)"], in: directory)
  }
  for patch in series {
    let path = patches.appendingPathComponent(patch.path)
    try run("git", ["apply", "--cached", "--whitespace=nowarn", path.path], in: directory)
    let tree = try run("git", ["write-tree"], in: directory)
    guard tree == patch.expectedTree else {
      throw Failure(
        "Incorrect source tree after \(patch.path). Expected \(patch.expectedTree), got \(tree)")
    }
  }
  if let generatedTree = source.generatedTree {
    #if os(macOS)
      try generateKernels(in: directory, expectedTree: generatedTree)
    #else
      Output.info("dependency.generate_skipped platform=linux tree=\(generatedTree)")
    #endif
  }
  try files.createDirectory(at: output, withIntermediateDirectories: true)
  try run("git", ["checkout-index", "--all", "--prefix=\(output.path)/"], in: directory)
}

#if os(macOS)
  /// Regenerate the kernel sources that mlx-swift commits for each MLX release.
  /// This runs the same scripts as mlx-swift's tools/update-mlx.sh without its
  /// CMake configuration, which downloads packages that the kernels do not use.
  func generateKernels(in directory: URL, expectedTree: String) throws {
    Output.info("dependency.generate target=mlx-generated")
    try ensureMetalToolchain()
    // The upstream scripts split paths at spaces, so generate outside Products.
    let package = files.temporaryDirectory.appendingPathComponent("lmd-mlx-\(UUID().uuidString)")
    try files.createDirectory(at: package, withIntermediateDirectories: false)
    defer {
      do {
        try files.removeItem(at: package)
      } catch {
        Output.error("dependency.cleanup_failed path=\(package.path) error=\(error)")
      }
    }
    try run("git", ["checkout-index", "--all", "--prefix=\(package.path)/"], in: directory)
    let mlx = package.appendingPathComponent("Source/Cmlx/mlx")
    let backend = mlx.appendingPathComponent("mlx/backend")
    let generated = package.appendingPathComponent("Source/Cmlx/mlx-generated")
    try files.removeItem(at: generated.appendingPathComponent("metal"))
    for file in try files.contentsOfDirectory(at: generated, includingPropertiesForKeys: nil)
    where file.pathExtension == "cpp" {
      try files.removeItem(at: file)
    }

    // The Metal script omits SDK headers only when their path contains "Xcode.app".
    // This link satisfies that check when Xcode has a versioned name.
    let sdk = package.appendingPathComponent("Xcode.app")
    let sdkPath = try run("xcrun", ["--sdk", "macosx", "--show-sdk-path"])
    try files.createSymbolicLink(at: sdk, withDestinationURL: URL(fileURLWithPath: sdkPath))
    let metal = backend.appendingPathComponent("metal")
    let metalScript = metal.appendingPathComponent("make_compiled_preamble.sh").path
    let list = try String(
      contentsOf: metal.appendingPathComponent("CMakeLists.txt"), encoding: .utf8)
    for match in list.matches(of: #/make_jit_source\(\s*([A-Za-z0-9_/]+)/#) {
      try run(
        "bash",
        [
          metalScript, generated.path, "cc", mlx.path, String(match.1), "-isysroot \(sdk.path)",
        ])
    }
    try run(
      "bash",
      [
        backend.appendingPathComponent("cpu/make_compiled_preamble.sh").path,
        generated.appendingPathComponent("compiled_preamble.cpp").path, "c++", mlx.path, "TRUE",
        "arm64",
      ])
    try run("bash", [package.appendingPathComponent("tools/fix-metal-includes.sh").path])

    let paths = ["--force", "--all", "Source/Cmlx/mlx-generated"]
    try run("git", ["--work-tree=\(package.path)", "add"] + paths, in: directory)
    let tree = try run("git", ["write-tree"], in: directory)
    guard tree == expectedTree else {
      throw Failure(
        "Incorrect source tree after generating kernels. Expected \(expectedTree), got \(tree)")
    }
  }

  /// Xcode distributes Metal Toolchain as a separate component.
  func ensureMetalToolchain() throws {
    do {
      try run("xcrun", ["metal", "--version"])
    } catch {
      Output.error("dependency.metal_toolchain_missing error=\(error)")
      try downloadMetalToolchain()
    }
  }

  /// Apple's download catalog sometimes fails to answer. Wait and try again after each delay.
  func downloadMetalToolchain() throws {
    let firstDelay: TimeInterval = 15
    let secondDelay: TimeInterval = 60
    let swiftMK = ProcessInfo.processInfo.environment["SWIFT_MK_BIN"] ?? "swift-mk"
    let arguments = ["toolchain", "download-component", "MetalToolchain"]
    for delay in [firstDelay, secondDelay] {
      do {
        try run(swiftMK, arguments)
        return
      } catch {
        Output.error("dependency.metal_toolchain_retry seconds=\(delay) error=\(error)")
        _ = DispatchSemaphore(value: 0).wait(timeout: .now() + delay)
      }
    }
    try run(swiftMK, arguments)
  }
#endif

func selectedPatches(for source: Catalog.Source) throws -> [Catalog.Patch] {
  var selected = source.patches
  if let buildProfile = source.buildProfile {
    guard let profile = source.profiles.first(where: { $0.name == buildProfile }) else {
      throw Failure("Missing build profile \(buildProfile)")
    }
    selected.append(profile.patch)
  }
  if let patch = source.buildPatch { selected.append(patch) }
  for patch in selected {
    try verify(patches.appendingPathComponent(patch.path), patch.sha256)
  }
  return selected
}

func prepare() throws {
  let manifest = patches.appendingPathComponent("manifest.json")
  let decoder = JSONDecoder()
  decoder.keyDecodingStrategy = .convertFromSnakeCase
  let catalog = try decoder.decode(Catalog.self, from: Data(contentsOf: manifest))
  let paths = ["SwiftLM/mlx-swift", "SwiftLM/mlx-swift-lm", "SwiftLM", "mlx-audio-swift"]
  let packages = [
    "ml-explore/mlx-swift", "ml-explore/mlx-swift-lm", "SharpAI/SwiftLM",
    "Neywa-Labs/mlx-audio-swift",
  ]
  let sources = catalog.sources + catalog.archiveOnly
  guard sources.map(\.upstreamRepository) == packages else {
    throw Failure("Expected mlx-swift, mlx-swift-lm, SwiftLM and mlx-audio-swift in the catalog.")
  }
  let series = try sources.map(selectedPatches)
  let key =
    try digest(manifest) + "\n"
    + digest(root.appendingPathComponent("Tools/prepare-sources/main.swift"))
  let stamp = destination.appendingPathComponent("inputs")
  if files.fileExists(atPath: stamp.path), try String(contentsOf: stamp, encoding: .utf8) == key,
    paths.allSatisfy({ path in
      files.fileExists(atPath: destination.appendingPathComponent(path + "/Package.swift").path)
    })
  {
    // Update the stamp file modification time when the inputs still match so Make
    // skips preparation on subsequent builds after a checkout updates file timestamps.
    try key.write(to: stamp, atomically: true, encoding: .utf8)
    return
  }
  try files.createDirectory(at: cache, withIntermediateDirectories: true)
  try files.createDirectory(at: products, withIntermediateDirectories: true)
  let scratch = products.appendingPathComponent("prepare-\(UUID().uuidString)")
  try files.createDirectory(at: scratch, withIntermediateDirectories: false)
  defer {
    do {
      try files.removeItem(at: scratch)
    } catch {
      Output.error("dependency.cleanup_failed path=\(scratch.path) error=\(error)")
    }
  }
  let staged = scratch.appendingPathComponent("Patched")
  let shortCommitLength = 7
  for index in paths.indices.reversed() {
    let label =
      sources[index].buildProfile
      ?? String(sources[index].upstreamCommit.prefix(shortCommitLength))
    Output.info(
      "dependency.prepare target=\(sources[index].upstreamRepository) ref=\(label)")
    try replay(
      sources[index],
      series: series[index],
      scratch: scratch,
      output: staged.appendingPathComponent(paths[index]))
  }
  try key.write(to: staged.appendingPathComponent("inputs"), atomically: true, encoding: .utf8)
  try installPreparedSources(staged, in: scratch)
}

func installPreparedSources(_ staged: URL, in scratch: URL) throws {
  Output.info("dependency.install path=\(destination.path)")
  guard files.fileExists(atPath: destination.path) else {
    try files.moveItem(at: staged, to: destination)
    return
  }

  // A file that Finder creates during recursive cleanup can interrupt replacement.
  // Remove the old tree with the other temporary files after installing the new one.
  let previous = scratch.appendingPathComponent("Previous")
  try files.moveItem(at: destination, to: previous)
  do {
    try files.moveItem(at: staged, to: destination)
  } catch {
    try files.moveItem(at: previous, to: destination)
    throw error
  }
}

do {
  try prepare()
} catch {
  Output.error("LMD dependency preparation failed: \(error)")
  exit(1)
}
