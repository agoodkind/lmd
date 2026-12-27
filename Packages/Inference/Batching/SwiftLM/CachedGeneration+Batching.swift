//
//  CachedGeneration+Batching.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXLMCommon

private let log = AppLogger.logger(category: "CachedGenerationBatching")

extension CachedGeneration {
  func batchedReply(
    limit: Int,
    continuous: ContinuousBatcher?,
    speculative: SpeculativeBatcher?,
    chat: ChatCompletionRequest? = nil
  ) async throws -> AsyncStream<Generation>? {
    let textOnly: Bool
    let separate = continuous?.separateRows == true
    if let chat {
      guard chat.allowsBatching(parameters: params, parsesTools: separate),
        lmInput.audio == nil
      else { return nil }
      textOnly = lmInput.image == nil && lmInput.video == nil
    } else {
      guard config.activeDisk == nil, !params.usesHistoryPenalty else { return nil }
      textOnly = true
    }
    if textOnly, let native = config.nativeBatch,
      let stream = try await native.generate(
        tokens: promptTokens,
        limit: limit,
        parameters: params,
        store: promptCache,
        scope: cacheScope,
        prefill: slot.prefill)
    {
      return stream
    }
    guard config.activeDisk == nil else { return nil }
    if textOnly, let speculative,
      let stream = try await speculative.generate(
        tokens: promptTokens,
        limit: limit,
        parameters: params,
        permit: slot.permit,
        store: promptCache,
        scope: cacheScope,
        prefill: slot.prefill)
    {
      return stream
    }
    guard let continuous, params.supportsContinuousBatching, chat != nil || draftModelRef == nil
    else { return nil }
    return try await continuous.generate(
      tokens: promptTokens,
      input: lmInput,
      limit: limit,
      parameters: params,
      slot: slot,
      scope: cacheScope,
      decoder: separate ? batchDecoder : nil)
  }

  /// The ordinary path and the batcher share this decoder for tools and reasoning.
  private var batchDecoder: ContinuousBatcher.ChatDecoder {
    { [toolSpecs, enableThinking, thinkingPreOpened, params] context in
      ObservedTokens(
        makeChatTokenLoopHandler(
          tokenizer: context.tokenizer,
          configuration: context.configuration,
          tools: toolSpecs,
          toolCallPolicy: params.toolCallPolicy,
          enableThinking: enableThinking,
          thinkingPreOpened: thinkingPreOpened),
        progress: params.textProgress)
    }
  }
}
