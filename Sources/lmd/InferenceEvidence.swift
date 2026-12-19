//
//  InferenceEvidence.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation

private let log = AppLogger.logger(category: "InferenceEvidence")

enum InferenceEvidence {
  static func capture(root: URL, products: URL, evidence: URL) throws {
    log.debug("inference.capturing_inputs path=\(evidence.path, privacy: .public)")
    let git = URL(fileURLWithPath: "/usr/bin/git")
    let commands: [String: [String]] = [
      "revision.txt": ["rev-parse", "HEAD"],
      "status.txt": ["status", "--short"],
      "tracked.patch": ["diff", "--binary", "HEAD"],
    ]
    for (name, arguments) in commands {
      _ = try InferenceProcess.run(
        git, arguments, directory: root, output: evidence.appendingPathComponent(name))
    }
    let listing = try InferenceProcess.run(
      git, ["ls-files", "-z", "--others", "--exclude-standard"], directory: root)
    let prefixes = ["Sources/", "Tests/", "patches/", "Tools/"]
    let paths =
      listing
      .split(separator: 0)
      .compactMap { String(bytes: $0, encoding: .utf8) }
      .filter { path in prefixes.contains { path.hasPrefix($0) } }
    var hashes = try Dictionary(
      uniqueKeysWithValues: paths.map { path in
        try (path, digest(root.appendingPathComponent(path)))
      })
    for name in ["lmd", "lmd-serve", "lmd-model-host", "swiftlm/SwiftLM"] {
      hashes["Products/Build/\(products.lastPathComponent)/\(name)"] =
        try digest(products.appendingPathComponent(name))
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(hashes)
    try data.write(to: evidence.appendingPathComponent("input-hashes.json"), options: .atomic)
  }

  static func captureFixtures(_ fixtures: URL, evidence: URL) throws {
    let keys: Set<URLResourceKey> = [.isRegularFileKey]
    let prefix = fixtures.path + "/"
    var enumerationFailure: Error?
    guard
      let files = FileManager.default.enumerator(
        at: fixtures,
        includingPropertiesForKeys: Array(keys),
        errorHandler: { _, error in
          enumerationFailure = error
          return false
        })
    else { throw InferenceFailure("Cannot list the inference fixtures at \(fixtures.path).") }
    var hashes: [String: String] = [:]
    for case let file as URL in files {
      try Task.checkCancellation()
      let values = try file.resourceValues(forKeys: keys)
      if values.isRegularFile == true {
        hashes[String(file.path.dropFirst(prefix.count))] = try digest(file)
      }
    }
    if let enumerationFailure { throw enumerationFailure }
    log.debug("inference.fixtures_hashed count=\(hashes.count, privacy: .public)")
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    try encoder.encode(hashes).write(
      to: evidence.appending(component: "fixture-hashes.json"), options: .atomic)
  }

  private static func digest(_ path: URL) throws -> String {
    let data = try Data(contentsOf: path, options: .mappedIfSafe)
    return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }
}
