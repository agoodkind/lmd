//
//  DevTool+Signing.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-10.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDToolSupport

// MARK: - Signing

extension DevTool {
  func signLocal(targets: [String]) throws {
    let signing = try localSigningConfig()
    let selectedTargets = targets.isEmpty ? releaseSigningTargets() : targets
    let identity = try signingIdentityThroughSwiftMk(
      source: try signing.required("CODE_SIGN_IDENTITY"),
      team: signing["DEVELOPMENT_TEAM"])
    try signTargets(
      selectedTargets,
      identity: identity,
      bundleIdentifierPrefix: try signing.required("BUNDLE_ID_PREFIX")
    )
  }

  func signCI() throws {
    // swift-mk's canonical signing variable names come first; the APPLE_*
    // names stay as a fallback for older local environments.
    let identityCandidates = [
      environment.values["CODE_SIGN_IDENTITY"],
      environment.values["APPLE_CODE_SIGN_IDENTITY"],
    ]
    guard
      let identitySource = identityCandidates.compactMap(\.self).first(where: { !$0.isEmpty })
    else {
      throw ToolError.failure("ci-sign: CODE_SIGN_IDENTITY is required")
    }
    let teamCandidates = [
      environment.values["DEVELOPMENT_TEAM"],
      environment.values["APPLE_TEAM_ID"],
    ]
    let team = teamCandidates.compactMap(\.self).first { !$0.isEmpty }
    let identity = try signingIdentityThroughSwiftMk(source: identitySource, team: team)
    try signTargets(
      releaseSigningTargets(),
      identity: identity,
      bundleIdentifierPrefix: defaultBundleIdentifierPrefix
    )
  }

  private func releaseSigningTargets() -> [String] {
    productBinaries + ["swiftlm/SwiftLM"]
  }

  func signingIdentityThroughSwiftMk(source: String, team: String?) throws -> String {
    var settings = environment.values
    settings["CODE_SIGN_IDENTITY"] = source
    if let team, !team.isEmpty {
      settings["DEVELOPMENT_TEAM"] = team
    }
    let result = try runSwiftMkCaptured(["signing-identity"], environment: settings)
    let identity = result.output.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !identity.isEmpty else {
      throw ToolError.failure("Set CODE_SIGN_IDENTITY before signing LMD.")
    }
    return identity
  }

  func swiftMkBinaryPath() -> String? {
    if let path = environment.values["SWIFT_MK_BIN"], !path.isEmpty {
      return path
    }
    return executableOnPath("swift-mk", in: environment.values)
  }

  /// Run `swift-mk <arguments>` so the build routes its toolchain (tuist/xcodebuild)
  /// through the swift-mk chokepoint instead of naming those tools here. Fails when
  /// swift-mk is not resolvable, since the build cannot route without it.
  @discardableResult
  func runSwiftMk(_ arguments: [String], environment env: [String: String]? = nil) throws
    -> CommandResult
  {
    guard let bin = swiftMkBinaryPath() else {
      throw ToolError.failure(
        "swift-mk not found (set SWIFT_MK_BIN or install swift-mk); the build routes its "
          + "toolchain through swift-mk")
    }
    return try runPassthrough(bin, arguments, environment: env)
  }

  func runSwiftMkCaptured(_ arguments: [String], environment env: [String: String]? = nil) throws
    -> CommandResult
  {
    guard let bin = swiftMkBinaryPath() else {
      throw ToolError.failure(
        "swift-mk not found (set SWIFT_MK_BIN or install swift-mk); the build routes its "
          + "toolchain through swift-mk")
    }
    return try runCapturedStdout(bin, arguments, environment: env)
  }
}

// MARK: - Codesign targets

extension DevTool {
  func signTargets(
    _ targets: [String],
    identity: String,
    bundleIdentifierPrefix: String
  ) throws {
    for target in targets {
      let inputURL = URL(fileURLWithPath: target, relativeTo: repoRoot).standardizedFileURL
      let binaryPath =
        fileManager.fileExists(atPath: inputURL.path)
        ? inputURL
        : releaseBuildDirectory().appendingPathComponent(target)
      try signPath(
        binaryPath,
        identity: identity,
        identifier: "\(bundleIdentifierPrefix).\(binaryPath.lastPathComponent)"
      )
    }
    for bundle in resourceBundlesToSign() {
      let bundleName = bundle.deletingPathExtension().lastPathComponent
      try signPath(
        bundle,
        identity: identity,
        identifier: "\(bundleIdentifierPrefix).\(bundleName)"
      )
    }
  }

  /// Codesign a single Mach-O or bundle with the Hardened Runtime and a
  /// secure timestamp, then verify the signature.
  func signPath(_ path: URL, identity: String, identifier: String) throws {
    Output.debug("signPath path=\(path.path) identifier=\(identifier)")
    guard fileManager.fileExists(atPath: path.path) else {
      throw ToolError.failure("sign: not found: \(path.path)")
    }
    try runSwiftMk(
      ["codesign-run", "--mode", "binary", "--identifier", identifier, path.path],
      environment: mergedProcessEnvironment(["SWIFT_MK_SIGN_IDENTITY": identity]))
  }

  /// Resource bundles in the staged release directory that need a real
  /// signature for notarization. Today this is just the MLX shader bundle,
  /// but any future `*.bundle` Tuist drops alongside the binaries gets
  /// picked up automatically.
  func resourceBundlesToSign() -> [URL] {
    let staging = releaseBuildDirectory()
    let contents: [URL]
    do {
      contents = try fileManager.contentsOfDirectory(
        at: staging,
        includingPropertiesForKeys: nil
      )
    } catch {
      Output.notice("resourceBundlesToSign listing failed dir=\(staging.path) error=\(error)")
      return []
    }
    return contents.filter { $0.pathExtension == "bundle" }
  }

  func localSigningConfig() throws -> [String: String] {
    let signingURL = repoRoot.appendingPathComponent("config/signing.env")
    guard fileManager.fileExists(atPath: signingURL.path) else {
      throw ToolError.failure(
        "missing \(signingURL.path); cp config/signing.env.example config/signing.env and fill in your values"
      )
    }
    return try parseKeyValueFile(signingURL)
  }
}
