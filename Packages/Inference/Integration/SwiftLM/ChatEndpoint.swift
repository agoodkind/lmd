//
//  ChatEndpoint.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import HTTPTypes
import Hummingbird
import MLX
import MLXLMCommon
import NIOCore

private let log = AppLogger.logger(category: "ChatEndpoint")

enum ChatEndpoint: String, CaseIterable {
  case completion = "/v1/chat/completions"
  case template = "/apply-template"
  case tokenCount = "/v1/chat/completions/count_tokens"

  func preview(
    input: LMInput,
    container: ModelContainer,
    slot: GenerationSlot,
    stats: ServerStats
  ) async throws -> Response? {
    guard self != .completion else { return nil }
    slot.release()
    await slot.finishStats(fallback: stats)
    let data: Data
    let tokens = input.text.tokens
    if self == .template {
      let tokenizer = await container.tokenizer
      let rendered = tokenizer.decode(tokenIds: tokens.asArray(Int.self), skipSpecialTokens: false)
      data = try JSONEncoder().encode(["prompt": rendered])
    } else {
      data = try JSONEncoder().encode(["input_tokens": tokens.size])
    }
    return Response(
      status: .ok,
      headers: jsonHeaders(),
      body: .init(byteBuffer: ByteBuffer(bytes: data))
    )
  }
}
