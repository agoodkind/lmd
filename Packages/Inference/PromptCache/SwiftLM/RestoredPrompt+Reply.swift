//
//  RestoredPrompt+Reply.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import LMDModels
import LMDServing
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "RestoredPromptReply")

extension RestoredPrompt {
  func begin(
    _ context: ModelContext,
    input: LMInput,
    handler: ChatTokenLoopHandler,
    iterator: TokenIterator?
  ) async throws -> PreparedGeneration {
    if let selection {
      return try selectedReply(context, runs: selection.runs, skipped: selection.skipped)
    }
    var promptLayers = cache
    let stream: AsyncStream<Generation>
    if let boundary = hybridBoundary {
      return try hybridReply(
        context,
        input: input,
        handler: handler,
        iterator: iterator,
        boundary: boundary
      )
    }
    if let draft = request.draftModelRef {
      stream = try await speculativeReply(context, draft: draft)
    } else if request.config.mtpDrafter != nil || request.config.mtp {
      stream = try await multiTokenReply(context, input: input)
    } else if !skipCache, !request.config.turboKV,
      PromptCache.supportsReply(cache, allowStored: true)
    {
      let reply = try replyGeneration(
        context,
        input: input,
        handler: handler,
        iterator: iterator,
        recurrent: nil
      )
      saveReply(reply)
      return (reply.stream, nil)
    } else {
      stream = try chatGenerateStream(
        input: input,
        cache: cache,
        parameters: parameters,
        context: context,
        components: request.genComponents,
        tools: request.toolSpecs,
        enableThinking: request.enableThinking,
        thinkingPreOpened: request.thinkingPreOpened,
        suspensionSlot: suspensionSlot,
        preparedIterator: iterator
      ) { promptLayers = $0 }
    }
    return (stream, savePrompt(promptLayers))
  }

  private func hybridReply(
    _ context: ModelContext,
    input: LMInput,
    handler: ChatTokenLoopHandler,
    iterator: TokenIterator?,
    boundary: Int
  ) throws -> PreparedGeneration {
    if let snapshot = RecurrentReply(
      layers: snapshotLayers,
      promptCount: request.promptTokens.count
    ) {
      let reply = try replyGeneration(
        context,
        input: input,
        handler: handler,
        iterator: iterator,
        recurrent: snapshot
      )
      saveRecurrentReply(reply, snapshot: snapshot, boundary: boundary)
      return (reply.stream, nil)
    }
    let stream = try chatGenerateStream(
      input: input,
      cache: cache,
      state: state,
      parameters: parameters,
      context: context,
      components: request.genComponents,
      tools: request.toolSpecs,
      enableThinking: request.enableThinking,
      thinkingPreOpened: request.thinkingPreOpened,
      suspensionSlot: suspensionSlot,
      preparedIterator: iterator
    )
    return (stream, nil)
  }

  private func selectedReply(_ context: ModelContext, runs: [Range<Int>], skipped: Int) throws
    -> PreparedGeneration
  {
    try Task.checkCancellation()
    let layers = try SpecPrefillCache.make(
      for: context.model,
      tokenCount: request.promptTokens.count,
      retaining: runs,
      parameters: parameters,
      cachedPrefix: prefix > 0 ? cache : nil
    )
    request.slot.prefill.skippedTokens = skipped
    let selected = LMInput(text: sliceText(request.lmInput.text, from: prefix))
    // A later request can select different rows from the same prompt.
    let stream = try chatGenerateStream(
      input: selected,
      cache: layers,
      parameters: parameters,
      context: context,
      components: request.genComponents,
      tools: request.toolSpecs,
      enableThinking: request.enableThinking,
      thinkingPreOpened: request.thinkingPreOpened
    )
    return (stream, nil)
  }

  private func replyGeneration(
    _ context: ModelContext,
    input: LMInput,
    handler: ChatTokenLoopHandler,
    iterator: TokenIterator?,
    recurrent: RecurrentReply?
  ) throws -> ReplyGeneration {
    try ReplyGeneration(
      input: input,
      cache: cache,
      parameters: parameters,
      context: context,
      components: request.genComponents,
      handler: handler,
      recurrent: recurrent,
      state: recurrent == nil ? nil : state,
      permit: suspensionSlot?.permit,
      preparedIterator: iterator
    )
  }

  private func speculativeReply(_ context: ModelContext, draft: DraftModelRef) async throws
    -> AsyncStream<Generation>
  {
    log.debug("draft.started")
    let prepared = try await StandardDraftPrompt(
      input: request.lmInput,
      tokens: request.promptTokens,
      target: context.model,
      targetCache: cache,
      draft: draft.model,
      parameters: parameters,
      draftTokens: request.numDraftTokens,
      store: request.promptCache,
      scope: scope,
      prefill: request.slot.prefill
    ).prepare()
    return try chatGenerateStream(
      input: request.lmInput,
      cache: cache,
      parameters: parameters,
      context: context,
      draftModel: draft.model,
      numDraftTokens: request.numDraftTokens,
      tools: request.toolSpecs,
      enableThinking: request.enableThinking,
      thinkingPreOpened: request.thinkingPreOpened,
      preparedSpeculativeIterator: prepared
    )
  }

  private func multiTokenReply(_ context: ModelContext, input: LMInput) async throws
    -> AsyncStream<Generation>
  {
    let count = request.config.numMtpTokens
    if let drafter = request.config.mtpDrafter {
      // The target container keeps exclusive access until the drafter finishes this call.
      nonisolated(unsafe) let target = context
      nonisolated(unsafe) let layers = cache
      return try await drafter.perform { [parameters, request, scope] draft in
        let prepared = try await NativeMTPPrompt(
          input: input,
          tokens: request.promptTokens,
          target: target.model,
          targetCache: layers,
          drafter: draft.model,
          parameters: parameters,
          blockSize: mtpVerificationBlock(parameters: parameters, draftTokens: count),
          components: request.genComponents,
          store: request.promptCache,
          scope: scope,
          prefill: request.slot.prefill
        ).prepare()
        return try chatGenerateStream(
          input: input,
          cache: layers,
          parameters: parameters,
          context: target,
          components: request.genComponents,
          mtpDrafter: draft.model,
          numMTPTokens: count,
          tools: request.toolSpecs,
          enableThinking: request.enableThinking,
          thinkingPreOpened: request.thinkingPreOpened,
          preparedMTPIterator: prepared
        )
      }
    }
    guard let target = mtpContext(main: context, assistant: request.mtpAssistant) else {
      throw ValidationError("The selected model does not provide a compatible MTP head.")
    }
    return try chatGenerateStream(
      input: input,
      cache: cache,
      parameters: parameters,
      context: target,
      mtp: true,
      numMTPTokens: count,
      tools: request.toolSpecs,
      enableThinking: request.enableThinking,
      thinkingPreOpened: request.thinkingPreOpened
    )
  }

  private func savePrompt(_ layers: [KVCache]) -> (() async -> Void)? {
    guard hybridBoundary == nil, rotatingBoundary == nil, !skipCache,
      !hasRotatingLayer, request.draftModelRef == nil
    else { return nil }
    let store = request.promptCache
    let tokens = request.promptTokens
    let experts = request.config.experts
    return { [scope] in
      do { try experts?.throwIfFailed() } catch { return }
      await store.save(tokens: tokens, cache: layers, scope: scope)
    }
  }

  private func saveRecurrentReply(_ reply: ReplyGeneration, snapshot: RecurrentReply, boundary: Int)
  {
    let prefill = request.slot.prefill
    let store = request.promptCache
    let tokens = request.promptTokens
    let experts = request.config.experts
    request.slot.setReplyFinalizer { [scope] in
      let generated = await reply.finish()
      do { try experts?.throwIfFailed() } catch { return }
      await store.saveRecurrentReply(
        prompt: tokens,
        boundary: boundary,
        generated: generated,
        snapshot: snapshot,
        scope: scope,
        prefill: prefill
      )
    }
  }

  private func saveReply(_ reply: ReplyGeneration) {
    let prefill = request.slot.prefill
    let snapshot = ReplySnapshot(cache: cache)
    let store = request.promptCache
    let tokens = request.promptTokens
    let experts = request.config.experts
    request.slot.setReplyFinalizer { [scope] in
      let generated = await reply.finish()
      do { try experts?.throwIfFailed() } catch { return }
      await snapshot.save(
        prompt: tokens,
        generated: generated,
        to: store,
        scope: scope,
        prefill: prefill
      )
    }
  }
}
