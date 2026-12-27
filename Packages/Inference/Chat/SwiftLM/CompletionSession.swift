//
//  CompletionSession.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import LMDServing
import MLXLMCommon

private let log = AppLogger.logger(category: "CompletionSession")

struct CompletionSession {
  let config: ServerConfig
  let container: ModelContainer
  let promptCache: PromptCache
  let batcher: ContinuousBatcher?
  let speculativeBatcher: SpeculativeBatcher?
  let coreMLPrefill: CoreMLPrefill?
  let draft: DraftModelRef?
  let numDraftTokens: Int
  var dflash: DFlashDraftModel?
  var target: (any DFlashTargetModel)?
  var dflashBatcher: DFlashBatcher?
  var blockSize: Int?

  var usesDFlash: Bool { dflash != nil && target != nil }

  private var speculative: Bool {
    draft != nil || dflash != nil || speculativeBatcher != nil || dflashBatcher != nil
  }

  struct ChatPlan {
    let request: ChatCompletionRequest
    let reservation: GenerationSlot?
    let tokenizer: (any MLXLMCommon.Tokenizer)?
    let suppressed: Set<Int>
    let reasoning: ChatReasoning
    let guided: GuidedChat?
  }

  func chat(_ data: Data, endpoint: ChatEndpoint?) async throws -> ChatPlan {
    let generate = endpoint == .completion
    let request = try ChatCompletionRequest.decode(
      data,
      config: config,
      generate: generate,
      serialDFlash: dflash != nil && dflashBatcher == nil)
    let reservation = try await config.sparse?.reservePreparation()
    let tokenizer = try await request.logprobTokenizer(
      in: container, config: config, generate: generate, dflash: dflash != nil)
    let suppressed = try await request.validatedSuppression(
      config: config, container: container, speculative: speculative)
    let reasoning = try ChatReasoning(request, config: config)
    try await request.validateModelInput(config: config, container: container)
    try await request.validateCompression(config: config, container: container)
    let guided = try await GuidedChat.prepare(
      request,
      reasoning: reasoning,
      container: container,
      config: config,
      speculative: draft != nil || config.mtp || dflash != nil)
    if config.streamExperts, guided != nil {
      throw ChatConstraint.invalid(
        .responseFormat, "Streamed experts require unconstrained generation.")
    }
    return ChatPlan(
      request: request,
      reservation: reservation,
      tokenizer: tokenizer,
      suppressed: suppressed,
      reasoning: reasoning,
      guided: guided)
  }

  struct TextPlan {
    let request: TextCompletionRequest
    let reservation: GenerationSlot?
    let suppressed: Set<Int>
  }

  func text(_ data: Data) async throws -> TextPlan {
    if config.deepseekOCR {
      throw ChatConstraint.invalid(
        .messages, "Send one image to /v1/chat/completions for DeepSeek-OCR.")
    }
    let request = try TextCompletionRequest.decode(data, config: config)
    let reservation = try await config.sparse?.reservePreparation()
    let suppressed = try await request.validatedSuppression(
      config: config, container: container, speculative: speculative)
    try await request.validateCompression(config: config, container: container)
    return TextPlan(request: request, reservation: reservation, suppressed: suppressed)
  }

  func generation(
    _ input: LMInput,
    tokens: [Int],
    parameters: GenerateParameters,
    scope: PromptCacheScope,
    slot: GenerationSlot
  ) -> CachedGeneration {
    CachedGeneration(
      container: container,
      config: config,
      params: parameters,
      lmInput: input,
      promptTokens: tokens,
      promptCache: promptCache,
      cacheScope: scope,
      slot: slot,
      coreMLPrefill: coreMLPrefill,
      draftModelRef: draft,
      numDraftTokens: numDraftTokens)
  }

  func start(
    _ request: CachedGeneration,
    limit: Int,
    allowBatching: Bool,
    chat: ChatPlan? = nil
  ) async throws -> PreparedGeneration {
    if let dflash, let target {
      let flash = DFlashGeneration(
        request: request,
        target: target,
        draft: dflash,
        batcher: dflashBatcher,
        blockSize: blockSize,
        limit: limit)
      return (try await flash.reply(), nil)
    }
    // Separate rows parse reasoning, but only the ordinary path can enforce its token budget.
    let separate =
      batcher?.separateRows == true && request.genComponents.logitProcessorFactory == nil
    if allowBatching || separate,
      let stream = try await request.batchedReply(
        limit: limit, continuous: batcher, speculative: speculativeBatcher, chat: chat?.request)
    {
      return (stream, nil)
    }
    var generation = request
    let input = request.lmInput
    if let chat, config.sparse != nil, input.image == nil, input.audio == nil, input.video == nil {
      generation.protected = try await SpecPrefill.protectedTokens(
        messages: chat.request.messages,
        tools: request.toolSpecs,
        context: chat.reasoning.context(enabled: request.enableThinking),
        tokens: request.promptTokens,
        container: container)
    }
    return try await generation.start()
  }
}
