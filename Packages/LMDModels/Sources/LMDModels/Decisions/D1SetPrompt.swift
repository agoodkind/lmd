//
//  D1SetPrompt.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXDecisions
import MLXLMCommon

/// A group shares one state. Each question ends at its own assistant answer position.
struct D1SetPrompt {
  struct Slot {
    let position: Int
    let forms: [[Int]]
    let temperature: Double
  }

  let tokens: [Int]
  let groups: [Int32]
  let slots: [Slot]

  static func specialTokens(in directory: URL) throws -> [String] {
    struct Metadata: Decodable {
      struct Token: Decodable {
        let content: String
        let special: Bool
      }

      let addedTokens: [Token]?
      let addedTokensDecoder: [String: Token]?
    }
    var labels: Set<String> = [
      "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
      "<|image|>", "<|video|>", "<think>", "</think>", "<|startoftext|>",
    ]
    for filename in ["tokenizer_config.json", "tokenizer.json"] {
      let url = directory.appendingPathComponent(filename)
      guard FileManager.default.fileExists(atPath: url.path) else { continue }
      let data = try Data(contentsOf: url, options: .mappedIfSafe)
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let metadata = try decoder.decode(Metadata.self, from: data)
      let added = (metadata.addedTokens ?? []) + Array((metadata.addedTokensDecoder ?? [:]).values)
      for token in added where token.special && token.content.count > 1 {
        labels.insert(token.content)
      }
    }
    return labels.filter { !$0.contains("\u{200b}") }.sorted { $0.count > $1.count }
  }

  init(
    state: DecisionState?,
    media: String,
    questions: ArraySlice<DecisionRequest.NamedQuestion>,
    tokenizer: any Tokenizer,
    settings: D1SetSettings,
    calibration: D1Calibration,
    specialTokens: [String],
    limit: Int
  ) throws {
    func plain(_ string: String) -> String {
      var value = string
      for label in specialTokens where value.contains(label) {
        let escaped = String(label.prefix(1)) + "\u{200b}" + label.dropFirst()
        value = value.replacingOccurrences(of: label, with: escaped)
      }
      return value
    }
    func encode(_ value: String) -> [Int] { tokenizer.encode(text: value, addSpecialTokens: false) }
    let header = state == nil ? "" : "QUESTION:\n"
    let body = state.map { plain(D1Prompt.stateBlock($0)) + "\n" + header } ?? ""
    let prefix = (tokenizer.bosToken ?? "") + "<|im_start|>user\n" + media + body
    var ids = [Int]()
    var membership = [Int32]()
    var positions = [Slot]()
    for (index, named) in questions.enumerated() {
      try Task.checkCancellation()
      let question = named.question
      let aliases = try D1Prompt.aliases(
        for: question, tokenizer: tokenizer, scheme: settings.scheme)
      let forms = try D1Prompt.readoutIDs(question, aliases: aliases, tokenizer: tokenizer)
      let block = D1Prompt.questionBlock(question, codes: aliases.map(\.code))
      let suffix = plain(block) + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
      let part = encode((index == 0 ? prefix : header) + suffix)
      let own = index == 0 ? encode(suffix).count : part.count
      guard own > 0, own <= part.count else {
        throw DecisionError.missingToken("Cannot locate the D1 question in the tokenized prompt.")
      }
      guard part.count <= limit - ids.count else {
        throw DecisionError.inputTooLong(positions: ids.count + part.count, maximum: limit)
      }
      ids.append(contentsOf: part)
      membership.append(contentsOf: repeatElement(-1, count: part.count - own))
      membership.append(contentsOf: repeatElement(Int32(index + 1), count: own))
      positions.append(
        Slot(
          position: ids.count - 1,
          forms: forms,
          temperature: calibration.temperature(for: question)))
    }
    tokens = ids
    groups = membership
    slots = positions
  }
}
