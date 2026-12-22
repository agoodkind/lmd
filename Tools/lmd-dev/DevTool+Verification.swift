//
//  DevTool+Verification.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Foundation
import LMDToolSupport

extension DevTool {
  private static let verificationRoot = URL(
    fileURLWithPath: "/Volumes/Scratch/tmp", isDirectory: true)
  private static let verificationPrefix = "lmd-verify."

  private struct Fingerprint: Equatable {
    let seconds: Int
    let nanoseconds: Int
    let digest: String

    init(_ path: URL, tool: DevTool) throws {
      var attributes = stat()
      guard lstat(path.path, &attributes) == 0 else {
        throw ToolError.failure("Cannot read modification time for \(path.path).")
      }
      seconds = attributes.st_mtimespec.tv_sec
      nanoseconds = attributes.st_mtimespec.tv_nsec
      digest = try tool.verifyDigest(path)
    }
  }

  func verifyDigest(_ path: URL) throws -> String {
    let data = try Data(contentsOf: path, options: .mappedIfSafe)
    guard !data.isEmpty else {
      throw ToolError.failure("Empty verification input at \(path.path).")
    }
    return sha256Hex(of: data)
  }

  private func verificationDirectory() throws -> URL {
    let directory = Self.verificationRoot.appending(
      component: Self.verificationPrefix + UUID().uuidString)
    try fileManager.createDirectory(
      at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    return directory
  }

  func withVerificationDirectory<Value>(_ verify: (URL) throws -> Value) throws -> Value {
    let directory = try verificationDirectory()
    Output.debug("verification.directory_created path=\(directory.path)")
    let result = Result { try verify(directory) }
    do {
      try removeVerificationDirectory(directory)
    } catch {
      let cleanup = (error as? ToolError)?.description ?? error.localizedDescription
      if case .failure(let primary) = result {
        let message = (primary as? ToolError)?.description ?? primary.localizedDescription
        throw ToolError.failure("\(message)\n\(cleanup)")
      }
      throw ToolError.failure(cleanup)
    }
    return try result.get()
  }

  private func removeVerificationDirectory(_ directory: URL) throws {
    let name = directory.lastPathComponent
    guard directory.deletingLastPathComponent().path == Self.verificationRoot.path,
      name.hasPrefix(Self.verificationPrefix),
      UUID(uuidString: String(name.dropFirst(Self.verificationPrefix.count))) != nil
    else { throw ToolError.failure("Invalid verification directory \(directory.path).") }

    do {
      try fileManager.removeItem(at: directory)
    } catch {
      let primary = error.localizedDescription
      Output.warning("verification.remove_item_failed path=\(directory.path) error=\(primary)")
      do {
        if !verificationDirectoryIsAbsent(directory) {
          try removeVerificationTree(directory)
        }
      } catch {
        let fallback = (error as? ToolError)?.description ?? error.localizedDescription
        throw ToolError.failure(
          "Cannot remove verification directory \(directory.path). \(primary)\n\(fallback)")
      }
    }
    guard verificationDirectoryIsAbsent(directory) else {
      throw ToolError.failure("Cannot confirm removal of verification directory \(directory.path).")
    }
  }

  private func verificationDirectoryIsAbsent(_ directory: URL) -> Bool {
    var attributes = stat()
    return lstat(directory.path, &attributes) == -1 && errno == ENOENT
  }

  private func removeVerificationTree(_ directory: URL) throws {
    Output.debug("verification.remove_tree_started path=\(directory.path)")
    let cleanupTimeout: TimeInterval = 30
    let terminationTimeout: TimeInterval = 2
    let remove = Process()
    remove.executableURL = URL(fileURLWithPath: "/bin/rm")
    remove.arguments = ["-r", "--", directory.path]
    remove.standardInput = FileHandle.nullDevice
    try remove.run()
    guard waitForProcessExit(remove, timeout: cleanupTimeout) else {
      remove.terminate()
      if !waitForProcessExit(remove, timeout: terminationTimeout), remove.isRunning {
        _ = kill(remove.processIdentifier, SIGKILL)
        if !waitForProcessExit(remove, timeout: terminationTimeout) {
          throw ToolError.failure("Recursive removal timed out and did not stop.")
        }
      }
      throw ToolError.failure(
        "Recursive removal did not finish within \(Int(cleanupTimeout)) seconds.")
    }
    guard remove.terminationReason == .exit, remove.terminationStatus == 0 else {
      throw ToolError.failure("Recursive removal failed with status \(remove.terminationStatus).")
    }
    guard verificationDirectoryIsAbsent(directory) else {
      throw ToolError.failure("Recursive removal left a filesystem entry at \(directory.path).")
    }
  }

  private func accelerators(_ directory: URL) throws -> [URL] {
    let shaders = try fileManager.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: nil
    )
    .filter { $0.pathExtension == "metallib" }
    let required = Set(
      naxKernelSources.map { URL(fileURLWithPath: $0).lastPathComponent + ".metallib" })
    let expectedCount = 8
    guard shaders.count == expectedCount, Set(shaders.map(\.lastPathComponent)) == required else {
      throw ToolError.failure("Expected eight NAX libraries in \(directory.path).")
    }
    return shaders
  }

  private func fingerprint(_ root: URL) throws -> [URL: Fingerprint] {
    let resources = ["default.metallib", "swiftlm/SwiftLM", "swiftlm/LICENSE.ggml"]
    var paths = (productBinaries + resources).map { name in
      root.appending(path: name)
    }
    for directory in ["nax", "swiftlm/nax"] {
      paths += try accelerators(root.appending(path: directory))
    }
    return try Dictionary(uniqueKeysWithValues: paths.map { ($0, try Fingerprint($0, tool: self)) })
  }

  func verifyBuildReuse(_ configuration: String) throws {
    let count = try verifyBuildReuse(in: buildDirectory(configuration: configuration)) {
      let result = try runCapturedStdout("make", ["build", "CONFIG=\(configuration)"])
      try write(result.output)
      return result.output
    }
    try writeLine("Verified \(count) unchanged \(configuration) files.")
  }

  func verifyBuildReuse(in root: URL, build: () throws -> String) throws -> Int {
    let before = try fingerprint(root)
    let output = try build()
    // Make can skip the entire recipe. Only swift-mk prints a reuse message.
    guard output.isEmpty || output.contains("build up to date, skipping") else {
      throw ToolError.failure("Make rebuilt the \(root.lastPathComponent) products.")
    }
    guard try fingerprint(root) == before else {
      throw ToolError.failure(
        "A \(root.lastPathComponent) product changed its hash or modification time.")
    }
    return before.count
  }

  private func contents(_ directory: URL) throws -> [String: String] {
    let keys: Set<URLResourceKey> = [.isDirectoryKey, .isSymbolicLinkKey, .isRegularFileKey]
    var result: [String: String] = [:]
    for file in try fileManager.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: Array(keys))
    {
      let attributes = try file.resourceValues(forKeys: keys)
      let name = file.lastPathComponent
      if attributes.isSymbolicLink == true {
        let path = try fileManager.destinationOfSymbolicLink(atPath: file.path)
        result[name] = "link:" + path
      } else if attributes.isDirectory == true {
        for (child, hash) in try contents(file) { result[name + "/" + child] = hash }
      } else if attributes.isRegularFile == true {
        result[name] = try verifyDigest(file)
      } else {
        throw ToolError.failure("Unexpected package entry at \(file.path).")
      }
    }
    return result
  }

  private func checkRelease(_ root: URL) throws {
    for name in productBinaries + ["swiftlm/SwiftLM"] {
      let file = root.appending(path: name)
      guard fileManager.isExecutableFile(atPath: file.path) else {
        throw ToolError.failure("Expected an executable at \(file.path).")
      }
      _ = try runPassthrough("codesign", ["--verify", "--strict", file.path])
    }
    let resources = [
      "default.metallib", "swiftlm/default.metallib", "swiftlm/LICENSE.ggml",
      "mlx-swift_Cmlx.bundle/Contents/Info.plist",
      "mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib", "pdf.sb",
    ]
    for name in resources { _ = try verifyDigest(root.appending(path: name)) }
    for name in ["nax", "swiftlm/nax"] { _ = try accelerators(root.appending(path: name)) }
    for (name, command) in compatibilityCommandLinks {
      let link = root.appending(component: name)
      guard
        link.resolvingSymlinksInPath()
          == root.appending(component: command).resolvingSymlinksInPath(),
        try fileManager.destinationOfSymbolicLink(atPath: link.path) == command
      else { throw ToolError.failure("Expected \(name) to link to \(command).") }
    }
  }

  func verifyReleasePackage() throws {
    Output.debug("release.verification_started")
    let revision = try runCapturedStdout("git", ["rev-parse", "HEAD"]).output
      .trimmingCharacters(in: .whitespacesAndNewlines)
    guard try runCapturedStdout("git", ["status", "--porcelain"]).output.isEmpty else {
      throw ToolError.failure("Verify the Release package from a clean worktree.")
    }
    let staged = buildDirectory(configuration: "Release")
    let original = try contents(staged)
    let expectedCount = 30
    guard original.count == expectedCount else {
      throw ToolError.failure("Expected \(expectedCount) Release entries. Found \(original.count).")
    }
    let report = try withVerificationDirectory { work in
      try verifyReleasePackage(staged: staged, original: original, revision: revision, work: work)
    }
    try writeLine(report)
  }

  private func verifyReleasePackage(
    staged: URL, original: [String: String], revision: String, work: URL
  ) throws -> String {
    Output.debug("package.verifying revision=\(revision)")
    let archive = work.appending(component: "lmd-\(revision).zip")
    let extraction = work.appending(component: "extracted")
    _ = try runPassthrough("ditto", ["-c", "-k", "--keepParent", staged.path, archive.path])
    _ = try runPassthrough("unzip", ["-tq", archive.path])
    _ = try runPassthrough("ditto", ["-x", "-k", archive.path, extraction.path])
    let result = extraction.appending(component: "Release")
    guard try contents(result) == original else {
      throw ToolError.failure("The extracted package differs from the staged Release.")
    }
    try checkRelease(result)
    func version(_ root: URL) throws -> String {
      try runCapturedStdout(root.appending(component: "lmd").path, ["--version"]).output
        .trimmingCharacters(in: .whitespacesAndNewlines)
    }
    let extracted = try version(result)
    guard !extracted.isEmpty, try version(staged) == extracted else {
      throw ToolError.failure("The extracted command did not report the staged version.")
    }
    let digest = try verifyDigest(archive)
    let saved = work.appending(component: "copy.zip")
    try fileManager.copyItem(at: archive, to: saved)
    guard try verifyDigest(saved) == digest else {
      throw ToolError.failure("The copied Release archive changed its SHA-256 digest.")
    }
    return
      "Verified \(original.count) Release entries for \(revision) (\(extracted)). SHA-256 \(digest)"
  }
}
