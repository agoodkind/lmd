//
//  DevTool+ArchiveVerification.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDToolSupport

extension DevTool {
  private struct VerificationManifest: Decodable {
    struct Patch: Decodable { let path: String }

    struct Source: Decodable {
      let patches: [Patch]
      let upstreamCommit: String
    }

    let sources: [Source]
  }

  private func prepareCheck(_ name: String, in root: URL, expectMismatch: Bool = false) throws {
    Output.debug("archive.verifying scenario=\(name)")
    var settings = environment.values
    settings["TMPDIR"] = root.path
    settings["SWIFT_MK_POOL_CACHE_ROOT"] = root.path
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    task.arguments = ["make", "-f", "Tools/prepare-sources/prepare.mk", "prepare-sources"]
    task.currentDirectoryURL = root
    task.environment = settings
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = pipe
    let start = ContinuousClock.now
    try task.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    task.waitUntilExit()
    let duration = start.duration(to: .now)
    let content = try requireUTF8(data)
    try write(content)
    let rejected =
      task.terminationReason == .exit && task.terminationStatus != 0
      && content.contains("SHA-256 mismatch")
    guard expectMismatch ? rejected : task.terminationStatus == 0 else {
      throw ToolError.failure(
        "Unexpected archive result for \(name) with status \(task.terminationStatus).")
    }
    try writeLine("Verified \(name) in \(duration).")
  }

  private func requireUTF8(_ data: Data) throws -> String {
    guard let text = String(data: data, encoding: .utf8) else {
      throw ToolError.failure("Archive preparation returned invalid UTF-8.")
    }
    return text
  }

  private func copyVerificationInputs(to root: URL) throws {
    Output.debug("archive.copying_inputs directory=\(root.path)")
    let localCache = productsDirectory().appending(component: "Archives")
    let source: URL
    if let value = environment.values["SWIFT_MK_POOL_CACHE_ROOT"]?.trimmingCharacters(
      in: .whitespacesAndNewlines),
      !value.isEmpty
    {
      source = URL(fileURLWithPath: value).appending(component: "lmd-archives")
    } else {
      source = localCache
    }
    let cache = root.appending(component: "lmd-archives")
    try fileManager.createDirectory(at: cache, withIntermediateDirectories: false)
    let archives = try fileManager.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)
    for archive in archives where archive.lastPathComponent.hasSuffix(".tar.gz") {
      try fileManager.copyItem(
        at: archive.resolvingSymlinksInPath(),
        to: cache.appending(component: archive.lastPathComponent))
    }
    for name in ["Tools", "Products"] {
      try fileManager.createDirectory(
        at: root.appending(component: name), withIntermediateDirectories: false)
    }
    for folder in ["patches", "Tools/prepare-sources"] {
      try fileManager.copyItem(
        at: repoRoot.appending(path: folder), to: root.appending(path: folder))
    }
  }

  private func checkInvalidArchives(_ root: URL, checkManifests: () throws -> Void) throws {
    Output.debug("archive.testing_invalid_inputs directory=\(root.path)")
    let patches = root.appending(component: "patches")
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let input = try Data(contentsOf: patches.appending(component: "manifest.json"))
    let manifest = try decoder.decode(VerificationManifest.self, from: input)
    guard let source = manifest.sources.last, let name = source.patches.last?.path else {
      throw ToolError.failure("The final archive needs a patch for the corruption check.")
    }
    let patch = patches.appending(path: name)
    let stamp = root.appending(path: "Products/Patched/inputs")
    let archive = root.appending(path: "lmd-archives/\(source.upstreamCommit).tar.gz")
    for file in [patch, stamp, archive] {
      guard
        file.resolvingSymlinksInPath().path.hasPrefix(root.resolvingSymlinksInPath().path + "/"),
        fileManager.isReadableFile(atPath: file.path)
      else { throw ToolError.failure("Expected a private copy of \(file.lastPathComponent).") }
    }
    let original = try Data(contentsOf: patch)
    let invalid = Data("corrupt".utf8)
    try (original + invalid).write(to: patch, options: .atomic)
    // A whole-second timestamp comparison misses this change.
    let second = floor(Date().timeIntervalSince1970)
    let stampFraction = 0.1
    let patchFraction = 0.9
    try fileManager.setAttributes(
      [.modificationDate: Date(timeIntervalSince1970: second + stampFraction)],
      ofItemAtPath: stamp.path)
    try fileManager.setAttributes(
      [.modificationDate: Date(timeIntervalSince1970: second + patchFraction)],
      ofItemAtPath: patch.path)
    try prepareCheck("same-second patch rejection", in: root, expectMismatch: true)
    try checkManifests()
    try original.write(to: patch, options: .atomic)
    try invalid.write(to: archive, options: .atomic)
    try fileManager.moveItem(at: stamp, to: root.appending(component: "original-inputs"))
    try prepareCheck("corrupt archive rejection", in: root, expectMismatch: true)
    try checkManifests()
  }

  func verifyArchives() throws {
    Output.debug("archive.verification_started")
    try withVerificationDirectory(verifyArchives(in:))
    try writeLine("Verified all four package manifests after both invalid inputs.")
  }

  private func verifyArchives(in root: URL) throws {
    Output.debug("archive.verifying path=\(root.path)")
    try copyVerificationInputs(to: root)
    let prepared = root.appending(path: "Products/Patched")
    let packages = ["SwiftLM", "SwiftLM/mlx-swift", "SwiftLM/mlx-swift-lm", "mlx-audio-swift"]
    let files = packages.map { package in
      prepared.appending(path: package + "/Package.swift")
    }
    try prepareCheck("initial preparation", in: root)
    let hashes = try files.map(verifyDigest)
    func checkManifests() throws {
      guard try files.map(verifyDigest) == hashes else {
        throw ToolError.failure("Archive preparation changed a generated package manifest.")
      }
    }
    try prepareCheck("repeat preparation", in: root)
    try checkManifests()
    for (index, file) in files.enumerated() {
      try fileManager.moveItem(at: file, to: root.appending(component: "missing-\(index).swift"))
      try prepareCheck(
        "restoration of \(file.deletingLastPathComponent().lastPathComponent)", in: root)
      try checkManifests()
    }
    try checkInvalidArchives(root, checkManifests: checkManifests)
  }
}
