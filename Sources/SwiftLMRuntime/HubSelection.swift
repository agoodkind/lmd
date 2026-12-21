//
//  HubSelection.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLLM

private let log = AppLogger.logger(category: "HubSelection")

public struct HubSelection: Codable, Sendable {
  public enum Format: String, Codable, Sendable {
    case mlx
    case gguf
  }

  public struct Match: Codable, Sendable {
    public let slug: String
    public let format: Format
    public let draft: Bool
    public let files: [String]
  }

  public struct Invalid: LocalizedError, CustomStringConvertible {
    public let description: String

    public init(_ message: String) {
      description = message
    }

    public var errorDescription: String? { description }
  }

  public let format: Format?
  public let file: String?
  public let projector: String?

  public init(format: Format? = nil, file: String? = nil, projector: String? = nil) {
    self.format = format
    self.file = file
    self.projector = projector
  }

  public func validate() throws {
    guard let projector else { return }
    guard format != .mlx else { throw Invalid("Use --projector only with a GGUF model.") }
    guard Self.safePairPath(projector), GGUFVisionCheckpoint.isProjector(projector),
      Self.split(projector) == nil
    else { throw Invalid("Choose a single GGUF projector with an mmproj filename component.") }
    if let file {
      guard Self.isGGUFModel(file) else {
        throw Invalid("Use --file with a relative GGUF model path.")
      }
      try Self.validateDirectory(file, projector: projector)
    }
  }

  private static func safePairPath(_ path: String) -> Bool {
    safePath(path) && !path.contains(":") && !path.hasPrefix("~")
      && path.rangeOfCharacter(from: .controlCharacters) == nil
  }

  private static func validateDirectory(_ file: String, projector: String) throws {
    guard safePairPath(file),
      file.split(separator: "/").dropLast() == projector.split(separator: "/").dropLast()
    else {
      throw Invalid("Choose a projector in the same repository directory as the GGUF model.")
    }
    guard GGUFVisionCheckpoint.isProjector(projector, for: file) else {
      throw Invalid("Choose a projector with the same model prefix as the GGUF file.")
    }
  }

  public static func repository(_ slug: String) throws -> (namespace: String, name: String) {
    let parts = slug.components(separatedBy: "/")
    let componentCount = 2
    guard parts.count == componentCount,
      parts.allSatisfy({ part in
        !part.isEmpty && !part.hasPrefix(".") && !part.hasSuffix(".")
          && !part.contains("..")
          && part.allSatisfy { character in
            character.isASCII
              && (character.isLetter || character.isNumber || "._-".contains(character))
          }
      })
    else { throw Invalid("Use a Hugging Face repository ID in namespace/name format.") }
    return (parts[0], parts[1])
  }

  public static func matches(
    slug: String, tags: [String], paths: [String], format: Format?, draftsOnly: Bool
  ) -> [Match] {
    let markers = ["draft", "dflash", "eagle", "speculative", "mtp"]
    let labels = ([slug] + tags).map { $0.lowercased() }
    let draft = labels.contains { label in markers.contains(where: label.contains) }
    guard !draftsOnly || draft else { return [] }
    var matches: [Match] = []
    if format != .gguf, draft || labels.contains(where: { $0.contains("mlx") }),
      hasMLX(paths)
    {
      matches.append(Match(slug: slug, format: .mlx, draft: draft, files: []))
    }
    if format != .mlx {
      let files = ggufFiles(paths)
      let variants = files.filter { path in
        if let group = split(path), group.part != 1 { return false }
        do {
          return try shards(for: path, in: files).first == path
        } catch {
          log.debug("hub.incomplete_variant")
          return false
        }
      }
      if !variants.isEmpty {
        matches.append(Match(slug: slug, format: .gguf, draft: draft, files: variants))
      }
    }
    return matches
  }

  public func selectedFiles(in paths: [String]) throws -> [String] {
    try validate()
    guard paths.allSatisfy(Self.safePath) else {
      throw Invalid("The repository contains an invalid relative path.")
    }
    let gguf = Self.ggufFiles(paths)
    if let file {
      guard format != .mlx, gguf.contains(file) else {
        throw Invalid("Choose a GGUF model file from this repository with --file.")
      }
      return try includingProjector(Self.shards(for: file, in: gguf), paths: paths)
    }
    let mlx = Self.hasMLX(paths)
    if format == nil, mlx, !gguf.isEmpty {
      throw Invalid("This repository offers both formats. Choose --format mlx or --format gguf.")
    }
    if format == .gguf || (format == nil && !gguf.isEmpty) {
      guard let first = gguf.first else { throw Invalid("This repository lacks GGUF weights.") }
      let selected = try Self.shards(for: first, in: gguf)
      guard selected.count == gguf.count else {
        let choices = gguf.filter { path in
          Self.split(path).map { $0.part == 1 } ?? true
        }
        throw Invalid(
          "Choose one GGUF variant with --file \(choices.joined(separator: " or --file ")).")
      }
      return try includingProjector(selected, paths: paths)
    }
    guard projector == nil else { throw Invalid("A projector requires GGUF model weights.") }
    guard mlx else { throw Invalid("MLX needs config.json and safetensors or NPZ weights.") }
    let files = paths.filter(Self.mlxFile).sorted()
    var verified = Set<String>()
    for path in files where !verified.contains(path) && Self.split(path) != nil {
      verified.formUnion(try Self.shards(for: path, in: files))
    }
    return files
  }

  private func includingProjector(_ files: [String], paths: [String]) throws -> [String] {
    guard let projector, let first = files.first else { return files }
    try Self.validateDirectory(first, projector: projector)
    guard paths.contains(projector) else {
      throw Invalid("The repository lacks the selected projector \(projector).")
    }
    return files + [projector]
  }

  /// Publish the first GGUF shard only after the projector and all remaining shards.
  public func publicationOrder(for files: [String]) -> [String] {
    if let first = files.first, Self.isGGUFModel(first) {
      let rest = files.dropFirst()
      return rest.filter { $0 == projector } + rest.filter { $0 != projector } + [first]
    }
    let manifest = "model.safetensors.index.json"
    return files.filter { $0 == manifest }
      + files.filter { $0 != manifest && $0 != "config.json" }
      + files.filter { $0 == "config.json" }
  }

  public static func validateIndex(_ data: Data, files: [String]) throws {
    struct Index: Decodable {
      let weightMap: [String: String]
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let index = try decoder.decode(Index.self, from: data)
    let required = Set(index.weightMap.values)
    guard !required.isEmpty, required.isSubset(of: Set(files)) else {
      throw Invalid("The safetensors index requires missing weight files.")
    }
  }

  private static func safePath(_ path: String) -> Bool {
    let components = path.components(separatedBy: "/")
    return !path.contains("\\") && !path.contains("\0")
      && components.allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
  }

  private static func hasMLX(_ paths: [String]) -> Bool {
    paths.contains("config.json")
      && paths.contains { path in
        !path.contains("/") && (path.hasSuffix(".safetensors") || path.hasSuffix(".npz"))
      }
  }

  private static func mlxFile(_ path: String) -> Bool {
    let suffixes = [
      ".safetensors", ".npz", ".json", ".jinja", ".model", ".tiktoken", ".txt", ".vocab",
    ]
    return suffixes.contains(where: path.hasSuffix)
  }

  private static func isGGUFModel(_ path: String) -> Bool {
    let name = (path as NSString).lastPathComponent.lowercased()
    return name.hasSuffix(".gguf") && !GGUFVisionCheckpoint.isProjector(name)
  }

  private static func ggufFiles(_ paths: [String]) -> [String] {
    paths.filter(isGGUFModel).sorted()
  }

  private struct Split {
    let prefix: String
    let part: Int
    let total: String
    let suffix: String
  }

  private static func split(_ path: String) -> Split? {
    guard let match = path.wholeMatch(of: #/(.+)-([0-9]{5})-of-([0-9]{5})(\.[^.]+)/#),
      let number = Int(match.2)
    else { return nil }
    return Split(
      prefix: String(match.1), part: number, total: String(match.3), suffix: String(match.4))
  }

  private static func shards(for path: String, in files: [String]) throws -> [String] {
    guard let group = split(path) else { return [path] }
    guard let count = Int(group.total), count > 0, group.part > 0, group.part <= count,
      count <= files.count
    else { throw Invalid("Invalid or incomplete shard set for \(path).") }
    let available = Set(files)
    return try (1...count).map { index in
      let part = String(format: "%05d", index)
      let name = "\(group.prefix)-\(part)-of-\(group.total)\(group.suffix)"
      guard available.contains(name) else { throw Invalid("The repository lacks \(name).") }
      return name
    }
  }
}
