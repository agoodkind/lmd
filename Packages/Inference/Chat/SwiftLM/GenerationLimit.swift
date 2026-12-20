//
//  GenerationLimit.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Hummingbird
import NIOCore

private let log = AppLogger.logger(category: "GenerationLimit")

enum GenerationLimit {
  case allow(Int)
  case reject(Response)
}

// MTP, DFlash and streamed experts retain state outside the target's rotating cache.
// Use the rendered token count so media and template tokens consume the same budget as text.
func generationLimit(
  requested: Int,
  prompt: Int,
  config: ServerConfig,
  slot: GenerationSlot,
  stats: ServerStats,
  dflash: Bool = false
) async -> GenerationLimit {
  let promptLimit = [config.maxPromptTokens, config.generationPromptLimit].compactMap(\.self).min()
  if let rejection = await rejectLongPrompt(
    promptTokens: prompt, limit: promptLimit, slot: slot, stats: stats)
  {
    return .reject(rejection)
  }
  guard
    config.mtp || dflash || config.streamExperts || config.indexedAttention
      || config.fullVisionContext
      || config.sparse != nil || config.attentionFormat != nil || config.activeDisk != nil
      || config.flint,
    let capacity = config.ctxSize
  else {
    return .allow(requested)
  }
  guard prompt < capacity else {
    await slot.finishStats(fallback: stats)
    slot.release()
    let body = """
      {"error":{"message":"The prompt uses \(prompt) tokens. The \(capacity)-token context must fit the prompt and at least one reply token.","type":"invalid_request_error","code":"context_length_exceeded"}}
      """
    return .reject(
      Response(
        status: .badRequest,
        headers: jsonHeaders(),
        body: .init(byteBuffer: ByteBuffer(string: body))))
  }
  return .allow(min(requested, capacity - prompt))
}
