//
//  GGUFQwen4Pieces.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

/// Qwen4 looks up a complete pre-tokenized piece before attempting byte-pair merges.
public struct GGUFQwen4Pieces: Sendable {
  private let words: NSRegularExpression
  private let specials: NSRegularExpression
  private let prefix: [Int]

  public init(tokenizer: GGUFVocabulary, pattern: String) throws {
    words = try NSRegularExpression(pattern: pattern)
    let markers = tokenizer.markers
    guard !markers.contains("") else { throw GGUFError("Empty Qwen4 special token.") }
    let expression = markers.sorted { $0.count > $1.count }
      .map(NSRegularExpression.escapedPattern(for:))
      .joined(separator: "|")
    specials = try NSRegularExpression(pattern: expression)
    if tokenizer.addBOS, let bos = tokenizer.bos { prefix = [bos] } else { prefix = [] }
  }

  public func encode(
    text: String,
    addSpecialTokens: Bool,
    whole: (String) -> Int?,
    encodePiece: (String) -> [Int]
  ) -> [Int] {
    let normalized = text.precomposedStringWithCanonicalMapping
    let source = normalized as NSString
    var result = addSpecialTokens ? prefix : []
    func appendWords(_ range: NSRange) {
      for match in words.matches(in: normalized, range: range) {
        let piece = source.substring(with: match.range)
        let key = BytePairAlphabet.piece(piece.utf8)
        if let id = whole(key) {
          result.append(id)
        } else {
          result.append(contentsOf: encodePiece(piece))
        }
      }
    }
    var offset = 0
    for match in specials.matches(
      in: normalized, range: NSRange(location: 0, length: source.length))
    {
      appendWords(NSRange(location: offset, length: match.range.location - offset))
      let special = source.substring(with: match.range)
      result.append(contentsOf: encodePiece(special))
      offset = NSMaxRange(match.range)
    }
    appendWords(NSRange(location: offset, length: source.length - offset))
    return result
  }
}
