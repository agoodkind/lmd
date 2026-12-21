//
//  ModelFamilyProbe+Tokenizer.swift
//  MLXInferenceCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ModelFamilyProbeTokenizer")

private struct TokenEntry: Decodable {
  let id: Int?
  let content: String
  let special: Bool

  private enum CodingKeys: CodingKey {
    case id, content, special
  }

  init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    id = try fields.decodeIfPresent(Int.self, forKey: .id)
    content = try fields.decode(String.self, forKey: .content)
    special = try fields.decodeIfPresent(Bool.self, forKey: .special) ?? true
  }
}

// MARK: - TokenMetadata

private struct TokenMetadata: Decodable {
  let addedTokens: [TokenEntry]?
  let addedTokensDecoder: [String: TokenEntry]?
}

// MARK: - ModelFamilyProbe

extension ModelFamilyProbe {
  func matchesTokenizer(
    _ markers: [String: Int],
    in directory: URL,
    boundaries: Set<String> = [],
    vocabulary: Int = .max,
    ordinary: Set<String> = []
  ) throws -> Bool {
    var found = Set<String>()
    var resolved = markers
    var owners = [Int: String]()
    func matches(_ entry: TokenEntry, id: Int?) -> Bool {
      if !boundaries.isEmpty, let id {
        guard owners[id] == nil || owners[id] == entry.content else { return false }
        owners[id] = entry.content
      }
      if boundaries.contains(entry.content) {
        guard let id, (0..<vocabulary).contains(id), entry.special,
          entry.id == nil || entry.id == id,
          resolved[entry.content] == nil || resolved[entry.content] == id
        else { return false }
        resolved[entry.content] = id
        found.insert(entry.content)
        return true
      }
      guard let expected = markers[entry.content] else {
        return !markers.values.contains { $0 == id }
      }
      guard entry.special || ordinary.contains(entry.content),
        expected == id, entry.id == nil || entry.id == id
      else { return false }
      found.insert(entry.content)
      return true
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    for name in ["tokenizer_config.json", "tokenizer.json"] {
      let url = directory.appendingPathComponent(name)
      guard FileManager.default.fileExists(atPath: url.path) else { continue }
      let metadata = try decoder.decode(TokenMetadata.self, from: Data(contentsOf: url))
      for (id, token) in metadata.addedTokensDecoder ?? [:] {
        guard matches(token, id: Int(id)) else { return false }
      }
      for token in metadata.addedTokens ?? [] {
        guard matches(token, id: token.id) else { return false }
      }
    }
    return found.count == markers.count + boundaries.count
      && Set(resolved.values).count == found.count
  }
}
