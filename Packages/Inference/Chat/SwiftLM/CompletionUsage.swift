//
//  CompletionUsage.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import LMDServing

private let log = AppLogger.logger(category: "CompletionUsage")

struct CompletionUsage: Encodable {
  let tokens: TokenUsage
  let reuse: PromptReuse
  let reasoning: Int
  let dflash: DFlashUsage?
  private var timings: GenerationTimings?

  init(
    prompt: Int,
    generated: Int,
    reuse: PromptReuse = .miss,
    reasoning: Int = 0,
    dflash: DFlashUsage? = nil
  ) {
    tokens = TokenUsage(
      promptTokens: prompt, completionTokens: generated, totalTokens: prompt + generated)
    self.reuse = reuse
    self.reasoning = reasoning
    self.dflash = dflash
  }

  private enum Keys: String, CodingKey {
    case reuse = "prompt_tokens_details"
    case details = "completion_tokens_details"
    case dflash, timings
  }

  func encode(to encoder: Encoder) throws {
    try tokens.encode(to: encoder)
    var fields = encoder.container(keyedBy: Keys.self)
    try fields.encode(reuse, forKey: .reuse)
    try fields.encode(["reasoning_tokens": reasoning], forKey: .details)
    try fields.encodeIfPresent(dflash, forKey: .dflash)
    try fields.encodeIfPresent(timings, forKey: .timings)
  }

  private struct Chunk: Encodable {
    let id: String
    let object: String
    let created: Int
    let model: String
    let usage: CompletionUsage
    let choices: [Choice] = []
  }

  func event(
    model: String,
    timings: GenerationTimings,
    id: String = "chatcmpl-\(UUID().uuidString)",
    created: Int = Int(Date().timeIntervalSince1970),
    text: Bool = false
  ) -> String {
    // A buffered reply reports timings at the top level. A usage event includes them in usage.
    var usage = self
    usage.timings = timings
    let chunk = Chunk(
      id: id,
      object: text ? "text_completion" : "chat.completion.chunk",
      created: created,
      model: model,
      usage: usage)
    do {
      let data = try JSONEncoder().encode(chunk)
      guard let message = String(data: data, encoding: .utf8) else {
        throw CocoaError(.fileReadInapplicableStringEncoding)
      }
      return "data: \(message)\r\n\r\n"
    } catch {
      return sseErrorChunk(error)
    }
  }
}
