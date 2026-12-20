//
//  LogprobEntry.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXGuidedGeneration
import MLXLMCommon

private let log = AppLogger.logger(category: "LogprobEntry")

struct LogprobsContent: Encodable {
  let content: [LogprobEntry]
}

// MARK: - LogprobEntry

/// Each candidate reports its own token bytes, even when several tokens form one character.
struct LogprobEntry: Encodable, Sendable {
  // A token can end in the middle of a UTF-8 sequence.
  private static func decodePiece(_ bytes: [UInt8]) -> String {
    let decode: ([UInt8], UTF8.Type) -> String = String.init(decoding:as:)
    return decode(bytes, UTF8.self)
  }

  struct Alternative: Encodable, Sendable {
    var token: String
    let logprob: Double
    var bytes: [UInt8]

    init(_ value: GenerateTokenLogProbability, tokenizer: any MLXLMCommon.Tokenizer) {
      let decoded = tokenizer.decode(tokenIds: [value.token], skipSpecialTokens: false)
      let piece = tokenizer.convertIdToToken(value.token)
      if let piece, decoded.contains("\u{FFFD}") || (decoded.isEmpty && piece.hasPrefix("<0x")) {
        bytes = TokenizerVocabExtractor.tokenToBytes(piece)
      } else if let piece, piece.hasPrefix("▁"), !decoded.hasPrefix(" ") {
        bytes = Array(piece.replacingOccurrences(of: "▁", with: " ").utf8)
      } else {
        bytes = Array(decoded.utf8)
      }
      token = LogprobEntry.decodePiece(bytes)
      logprob = Double(value.logProbability)
    }

    var fields: [String: any Sendable] { ["token": token, "logprob": logprob, "bytes": bytes] }
  }

  private(set) var token: String
  let logprob: Double
  private(set) var bytes: [UInt8]
  private(set) var topLogprobs: [Alternative]
  private let metaspace: Bool

  init(_ scores: GenerateTokenLogProbabilities, tokenizer: any MLXLMCommon.Tokenizer) {
    let selected = Alternative(scores.chosen, tokenizer: tokenizer)
    metaspace = tokenizer.convertIdToToken(scores.chosen.token)?.hasPrefix("▁") == true
    token = selected.token
    logprob = selected.logprob
    bytes = selected.bytes
    // JSON cannot represent the negative infinity of a zero-probability token.
    topLogprobs = scores.topLogProbabilities.compactMap { candidate in
      guard candidate.logProbability.isFinite else { return nil }
      return Alternative(candidate, tokenizer: tokenizer)
    }
  }

  init(text: String, probability: Float) {
    token = text
    metaspace = false
    logprob = Double(probability)
    bytes = Array(text.utf8)
    topLogprobs = []
  }

  // SentencePiece strips a leading space at the start of a sequence.
  mutating func alignLeadingSpace(with visible: Substring.UTF8View) {
    guard metaspace, bytes.first == UInt8(ascii: " "), visible.first != bytes.first,
      visible.starts(with: bytes.dropFirst())
    else { return }
    bytes.removeFirst()
    token = LogprobEntry.decodePiece(bytes)
    for index in topLogprobs.indices where topLogprobs[index].bytes.first == UInt8(ascii: " ") {
      topLogprobs[index].bytes.removeFirst()
      topLogprobs[index].token = LogprobEntry.decodePiece(topLogprobs[index].bytes)
    }
  }

  var fields: [String: any Sendable] {
    ["token": token, "logprob": logprob, "bytes": bytes, "top_logprobs": topLogprobs.map(\.fields)]
  }

  enum CodingKeys: String, CodingKey {
    case token, logprob, bytes
    case topLogprobs = "top_logprobs"
  }
}
