//
//  DevTool+Registry.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation

struct RegistryComparison: Codable {
  enum CodingKeys: String, CodingKey {
    case addedFactoryKeys = "added_factory_keys"
    case checkout
    case commit
    case referenceVersions = "reference_versions"
    case registered
    case registrationScope = "registration_scope"
    case registrySha256 = "registry_sha256"
    case registrySources = "registry_sources"
    case removedFactoryKeys = "removed_factory_keys"
    case separateModelPaths = "separate_model_paths"
    case unmatchedText = "remaining_reference_text_keys_without_a_matching_key"
    case unmatchedVision = "reference_vision_keys_without_a_matching_key"
  }

  private static let kinds: Set<String> = ["text", "vision", "embedding"]
  private static let omniSource = "Libraries/MLXVLM/Models/Qwen3OmniChatFactory.swift"

  let referenceVersions: [String: String]
  let registrationScope: String
  let registrySources: [String: String]
  let separateModelPaths: [[String: String]]
  var registered: [String: [String]]
  var unmatchedText: [String]
  var unmatchedVision: [String]
  var registrySha256: [String: String]
  var commit: String
  var checkout: String?
  var addedFactoryKeys: [String: [String]]?
  var removedFactoryKeys: [String: [String]]?

  mutating func compare(
    root: URL,
    revision: String,
    read: (String) throws -> Data,
    digest: (Data) -> String
  ) throws {
    guard Set(registrySources.keys) == Self.kinds, Set(registered.keys) == Self.kinds else {
      throw ToolError.failure(
        "Provide text, vision and embedding registry sources and reference keys.")
    }
    let previous = registered
    var current: [String: [String]] = [:]
    var hashes: [String: String] = [:]
    for (kind, source) in registrySources {
      let data = try read(source)
      hashes[kind] = digest(data)
      let entries = try Self.entries(data, source: source)
      var keys = Set(entries.matches(of: #/(?m)^\s*"([^"]+)":/#).map { String($0.1) })
      if entries.contains("Qwen3OmniChatAdmission.modelType:") {
        let admission = try read(Self.omniSource)
        guard let text = String(data: admission, encoding: .utf8),
          let match = text.firstMatch(of: #/public static let modelType = "([^"]+)"/#)
        else {
          throw ToolError.failure("Cannot read the Qwen3 Omni model type in \(Self.omniSource).")
        }
        keys.insert(String(match.1))
        hashes["qwen3_omni_admission"] = digest(admission)
      }
      guard !keys.isEmpty else { throw ToolError.failure("Missing factory keys in \(source).") }
      current[kind] = keys.sorted()
    }
    guard let text = current["text"], let vision = current["vision"],
      hashes["qwen3_omni_admission"] != nil
    else {
      throw ToolError.failure("Missing Qwen3 Omni registration in the prepared vision factory.")
    }
    addedFactoryKeys = try Self.difference(current, previous)
    removedFactoryKeys = try Self.difference(previous, current)
    unmatchedText.removeAll(where: text.contains)
    unmatchedVision.removeAll(where: vision.contains)
    registered = current
    registrySha256 = hashes
    checkout = root.path
    commit = revision
  }

  private static func entries(_ data: Data, source: String) throws -> Substring {
    guard let text = String(data: data, encoding: .utf8),
      let match = text.firstMatch(
        of:
          #/(?ms)ModelTypeRegistry<[^>]+> = (?:\.init\(creators: |makeRegistry\()\[\n(.*?)^    \]\)/#
      )
    else { throw ToolError.failure("Cannot read the model registry in \(source).") }
    return match.1
  }

  private static func difference(
    _ keys: [String: [String]], _ excluded: [String: [String]]
  ) throws -> [String: [String]] {
    var result: [String: [String]] = [:]
    for (kind, values) in keys {
      guard let other = excluded[kind] else {
        throw ToolError.failure("Missing comparison keys for \(kind).")
      }
      result[kind] = Set(values).subtracting(other).sorted()
    }
    return result
  }
}

// MARK: - DevTool

extension DevTool {
  func verifyRegistry() throws {
    let reference = repoRoot.appending(path: "Tests/Fixtures/inference/registry.json")
    let decoder = JSONDecoder()
    var report = try decoder.decode(RegistryComparison.self, from: Data(contentsOf: reference))
    let revision = try runCapturedStdout("git", ["rev-parse", "HEAD"]).output
      .trimmingCharacters(in: .whitespacesAndNewlines)
    let library = patchedSwiftLM.appending(component: "mlx-swift-lm")
    try report.compare(
      root: repoRoot,
      revision: revision,
      read: { try Data(contentsOf: library.appending(path: $0)) },
      digest: sha256Hex(of:))
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    guard let json = try String(data: encoder.encode(report), encoding: .utf8) else {
      throw ToolError.failure("Cannot encode the registry comparison.")
    }
    try writeLine(json)
  }
}
