//
//  DevTool+BuildStamps.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-06.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Foundation
import SwiftMkCore

// MARK: - Build stamps

extension DevTool {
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
      return "tuist_resolved=\(sha256Hex(of: data))\nmetal=\(metalVersion)\n"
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
    kernelsDirectory: URL,
    deploymentTarget: String,
    presentSources: [String]
  ) -> String? {
    Output.debug("naxStampInputs kernels=\(presentSources.count)")
    guard let metalVersion = metalCompilerVersion() else {
      return nil
    }
    do {
      let head = try runCaptured(
        "git", ["-C", kernelsDirectory.path, "rev-parse", "HEAD"]
      ).output.trimmingCharacters(in: .whitespacesAndNewlines)
      let status = try runCaptured(
        "git", ["-C", kernelsDirectory.path, "status", "--porcelain", "--", "."]
      ).output.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !head.isEmpty, status.isEmpty else {
        return nil
      }
      let kernelList = presentSources.sorted().joined(separator: ",")
      return [
        "mlx-swift=\(head)",
        "deployment=\(deploymentTarget)",
        "metal=\(metalVersion)",
        "kernels=\(kernelList)",
      ].joined(separator: "\n") + "\n"
    } catch {
      Output.debug("nax stamp git probe failed error=\(error)")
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
