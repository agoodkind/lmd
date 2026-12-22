//
//  GGUFQwen4Tokenizer.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import MLX
import MLXLMCommon

private let log = MLXLogger(label: "GGUFQwen4Tokenizer")

typealias GGUFTokenizer = LMDGGUF.GGUFVocabulary

extension GGUFTokenizer {
  // The tokenizer loader accepts a directory. Materialize only tokenizer metadata.
  func load(using loader: any TokenizerLoader) async throws -> any Tokenizer {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString
    )
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer {
      do {
        try FileManager.default.removeItem(at: directory)
      } catch {
        log.error("vocabulary.cleanup_failed")
      }
    }
    log.debug("vocabulary.loading")
    let files = try files()
    try files.tokenizer.write(to: directory.appendingPathComponent("tokenizer.json"))
    try files.configuration.write(to: directory.appendingPathComponent("tokenizer_config.json"))
    let base = try await loader.load(from: directory)
    guard usesQwen4 else { return base }
    return try GGUFQwen4Tokenizer(base: base, tokenizer: self)
  }
}

// MARK: - GGUFQwen4Tokenizer

struct GGUFQwen4Tokenizer: Tokenizer {
  private let base: any Tokenizer
  private let pieces: GGUFQwen4Pieces

  var bosToken: String? { base.bosToken }
  var eosToken: String? { base.eosToken }
  var unknownToken: String? { base.unknownToken }

  init(base: any Tokenizer, tokenizer: GGUFTokenizer) throws {
    self.base = base
    pieces = try GGUFQwen4Pieces(tokenizer: tokenizer, pattern: tokenizer.expression)
  }

  func encode(text: String, addSpecialTokens: Bool) -> [Int] {
    pieces.encode(text: text, addSpecialTokens: addSpecialTokens) { key in
      guard let id = base.convertTokenToId(key), base.convertIdToToken(id) == key else {
        return nil
      }
      return id
    } encodePiece: { piece in
      base.encode(text: piece, addSpecialTokens: false)
    }
  }

  func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
    base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
  }

  func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
  func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }

  func applyChatTemplate(
    messages: [[String: any Sendable]],
    tools: [[String: any Sendable]]?,
    additionalContext: [String: any Sendable]?
  ) throws -> [Int] {
    let rendered = try base.applyChatTemplate(
      messages: messages,
      tools: tools,
      additionalContext: additionalContext
    )
    return encode(
      text: base.decode(tokenIds: rendered, skipSpecialTokens: false),
      addSpecialTokens: false
    )
  }
}
