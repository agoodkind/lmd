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
    handler: ChatHandler,
    iterator: TokenIterator?
  ) async throws -> PreparedGeneration {
    if let selection {
      return try selectedReply(
        context, handler: handler, runs: selection.runs, skipped: selection.skipped)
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
      stream = try await speculativeReply(context, draft: draft, handler: handler)
    } else if request.config.mtpDrafter != nil || request.config.mtp {
      stream = try await multiTokenReply(context, input: input, handler: handler)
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
    } else if let model = context.model as? any BlockDiffusionLanguageModel {
      let sequence = try BlockDiffusionTokenIterator(
        input: input,
        model: model,
        cache: cache,
        parameters: parameters,
        components: request.genComponents)
      stream = handler.generate(sequence, input: input, context: context)
    } else {
      let sequence = try iterator ?? tokenIterator(context, input: input, cache: cache)
      promptLayers = sequence.cache
      stream = handler.generate(
        sequence,
        input: input,
        context: context,
        suspension: suspensionSlot,
        turn: turn(context))
    }
    return (stream, savePrompt(promptLayers))
  }

  private func hybridReply(
    _ context: ModelContext,
    input: LMInput,
    handler: ChatHandler,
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
    let sequence = try iterator ?? tokenIterator(context, input: input, cache: cache, state: state)
    let stream = handler.generate(
      sequence,
      input: input,
      context: context,
      suspension: suspensionSlot,
      turn: turn(context))
    return (stream, nil)
  }

  private func turn(_ context: ModelContext) -> ModelTurn? {
    ModelTurn(request.container, model: context.model)
  }

  private func tokenIterator(
    _ context: ModelContext, input: LMInput, cache: [KVCache], state: LMOutput.State? = nil
  ) throws -> TokenIterator {
    try TokenIterator(
      input: input,
      model: context.model,
      cache: cache,
      state: state,
      parameters: parameters,
      components: request.genComponents)
  }

  private func selectedReply(
    _ context: ModelContext, handler: ChatHandler, runs: [Range<Int>], skipped: Int
  ) throws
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
    let sequence = try tokenIterator(context, input: selected, cache: layers)
    return (
      handler.generate(
        sequence, input: selected, context: context, turn: turn(context)), nil
    )
  }

  private func replyGeneration(
    _ context: ModelContext,
    input: LMInput,
    handler: ChatHandler,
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
      preparedIterator: iterator,
      turn: turn(context)
    )
  }

  private func speculativeReply(
    _ context: ModelContext, draft: DraftModelRef, handler: ChatHandler
  ) async throws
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
    let iterator =
      try prepared
      ?? SpeculativeTokenIterator(
        input: request.lmInput,
        mainModel: context.model,
        draftModel: draft.model,
        mainCache: cache,
        parameters: parameters,
        numDraftTokens: request.numDraftTokens,
        nativeDraftCache: StandardDraftPrompt.usesNativeDraft(parameters))
    return handler.generate(iterator, input: request.lmInput, context: context)
  }

  private func multiTokenReply(
    _ context: ModelContext, input: LMInput, handler: ChatHandler
  ) async throws -> AsyncStream<Generation> {
    guard let drafter = request.config.mtpDrafter else {
      throw ValidationError("The selected model does not provide a compatible MTP head.")
    }
    // The target container keeps exclusive access until the drafter finishes this call.
    nonisolated(unsafe) let target = context
    nonisolated(unsafe) let layers = cache
    return try await drafter.perform { [parameters, request, scope] draft in
      let iterator = try await NativeMTPPrompt(
        input: input,
        tokens: request.promptTokens,
        target: target.model,
        targetCache: layers,
        drafter: draft.model,
        parameters: parameters,
        blockSize: mtpVerificationBlock(
          parameters: parameters, draftTokens: request.config.numMtpTokens),
        components: request.genComponents,
        store: request.promptCache,
        scope: scope,
        prefill: request.slot.prefill
      ).prepare()
      return handler.generate(
        iterator,
        input: input,
        context: target,
        turn: ModelTurn(request.container, model: target.model))
    }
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
