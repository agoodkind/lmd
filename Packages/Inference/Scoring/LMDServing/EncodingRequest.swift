//
//  EncodingRequest.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon

private struct EncodingRequest: Decodable {
  let content: String?
  let prompt: String?
  let addSpecial: Bool

  enum CodingKeys: String, CodingKey {
    case content, prompt
    case addSpecial = "add_special"
    case addSpecialTokens = "add_special_tokens"
  }

  init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    content = try fields.decodeIfPresent(String.self, forKey: .content)
    prompt = try fields.decodeIfPresent(String.self, forKey: .prompt)
    let special = try fields.decodeIfPresent(Bool.self, forKey: .addSpecial)
    let specialTokens = try fields.decodeIfPresent(Bool.self, forKey: .addSpecialTokens)
    addSpecial = special ?? specialTokens ?? false
  }
}

// MARK: - DecodingRequest

private struct DecodingRequest: Decodable {
  let tokens: [Int]
}

// MARK: - TokenList

private struct TokenList: Encodable {
  let tokens: [Int]
  var count: Int { tokens.count }

  func encode(to encoder: Encoder) throws {
    var output = encoder.container(keyedBy: CodingKeys.self)
    try output.encode(tokens, forKey: .tokens)
    try output.encode(count, forKey: .count)
  }

  private enum CodingKeys: String, CodingKey { case tokens, count }
}

// MARK: - Tokenizer output

public func tokenizerOutput(
  data: Data, tokenizer: any Tokenizer, decode: Bool
) throws -> Data {
  if decode {
    let request = try JSONDecoder().decode(DecodingRequest.self, from: data)
    guard
      request.tokens.allSatisfy({ token in
        token >= 0 && token <= Int(Int32.max) && tokenizer.convertIdToToken(token) != nil
      })
    else {
      throw DecodingError.dataCorrupted(
        .init(
          codingPath: [], debugDescription: "Unknown token ID for this model."))
    }
    let prompt = tokenizer.decode(tokenIds: request.tokens, skipSpecialTokens: false)
    return try JSONEncoder().encode(["prompt": prompt])
  }
  let request = try JSONDecoder().decode(EncodingRequest.self, from: data)
  guard let text = request.content ?? request.prompt,
    request.content == nil || request.prompt == nil
  else {
    throw DecodingError.dataCorrupted(
      .init(
        codingPath: [], debugDescription: "Supply exactly one of prompt or content."))
  }
  let tokens = tokenizer.encode(text: text, addSpecialTokens: request.addSpecial)
  return try JSONEncoder().encode(TokenList(tokens: tokens))
}
