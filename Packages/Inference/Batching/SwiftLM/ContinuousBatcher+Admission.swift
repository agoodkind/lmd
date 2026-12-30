//
//  ContinuousBatcher+Admission.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import LMDModels
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "ContinuousBatcherAdmission")

extension ContinuousBatcher {
  struct Admission {
    let tokens: [Int]
    let input: LMInput?
    let limit: Int
    let parameters: GenerateParameters
    let slot: GenerationSlot
    let requestScope: PromptCacheScope?
    let cacheStore: PromptCache
    let turbo: TurboKVPrecision?
    let continuation: AsyncStream<Generation>.Continuation
    let decoder: ContinuousBatcher.ChatDecoder?

    func prepare(_ context: ModelContext) async throws -> (Row, Bool)? {
      let cache = try context.model.newCache(parameters: parameters)
      let streamed = (context.model as? Qwen4MoEModel)?.expertStreaming != nil
      let indexed =
        streamed || context.model.usesQwen4VisionTurns ? Qwen4PromptState(cache) : nil
      guard let mode = mode(context, cache: cache, indexed: indexed) else { return nil }
      let (scope, hybrid) = mode
      let row = Row(
        context: context,
        prompt: tokens,
        limit: limit,
        parameters: parameters,
        cache: cache,
        scope: scope,
        prefill: slot.prefill,
        output: continuation,
        permit: slot.permit,
        chat: decoder?(context.withInlineReasoning))
      try row.storage?.throwIfFailed()
      row.indexed = indexed
      if hybrid || indexed != nil {
        await prepareHybrid(row, context: context, indexed: indexed)
        return (row, true)
      }
      if let vision = context.model as? any BatchedVisionDecoder {
        return try await prepareVision(row, model: vision)
      }
      guard input?.image == nil, input?.video == nil else { return nil }
      await restoreText(row)
      return (row, true)
    }

    private func mode(
      _ context: ModelContext, cache: [KVCache], indexed: Qwen4PromptState?
    ) -> (PromptCacheScope?, Bool)? {
      let streamedDense =
        (context.model as? MLXLLM.Qwen35Model)?.expertStreaming != nil
        && !cache.contains(where: \.recurrentPromptState)
      let hybrid = RecurrentBatchLayer.supports(context.model) && !streamedDense
      let scope: PromptCacheScope?
      if let turbo {
        guard parameters.kvBits == nil, parameters.kvCache == nil, parameters.maxKVSize == nil,
          parameters.attentionFormat == nil, let requestScope, !cache.isEmpty,
          cache.allSatisfy({ type(of: $0) == KVCacheSimple.self })
        else { return nil }
        scope = turbo.scope(requestScope)
      } else if let bits = parameters.kvBits {
        guard
          context.model is Qwen2Model || context.model is Qwen3Model || context.model is LlamaModel
            || context.model is any BatchedVisionDecoder,
          let layout = AffinePromptLayout(cache: cache, bits: bits),
          let requestScope
        else { return nil }
        scope = layout.scope(requestScope)
      } else if indexed != nil || hybrid {
        guard input?.image == nil, input?.video == nil, indexed != nil || supportsHybrid(cache)
        else { return nil }
        scope = requestScope
      } else if let format = parameters.attentionFormat {
        scope = requestScope
        guard
          streamedDense || context.model is Qwen2Model || context.model is Qwen3Model
            || context.model is any BatchedVisionDecoder,
          format == .int8 || format == .bf16, !cache.isEmpty,
          cache.allSatisfy({ ($0 as? StoredAttentionCache)?.format == format })
        else { return nil }
      } else if cache.isEmpty
        || !cache.allSatisfy({ layer in
          type(of: layer) == KVCacheSimple.self || type(of: layer) == RotatingKVCache.self
        })
      {
        return nil
      } else {
        scope = requestScope
      }
      return (scope, hybrid)
    }

    private func supportsHybrid(_ cache: [KVCache]) -> Bool {
      guard RecurrentBatchLayer.accepts(cache, parameters: parameters) else { return false }
      return cache.allSatisfy { layer in
        guard let capacity = layer.maxSize else { return true }
        return tokens.count <= capacity && limit <= capacity - tokens.count
      }
    }

    private func prepareHybrid(_ row: Row, context: ModelContext, indexed: Qwen4PromptState?) async
    {
      let scope = row.scope
      let cache = row.snapshotLayers
      let marker = context.tokenizer.convertTokenToId("<|im_start|>")
      let turn = hybridCacheBoundary(promptTokens: tokens, imStartId: marker, cache: cache)
      if let boundary = turn ?? (indexed != nil && tokens.count > 1 ? tokens.count - 1 : nil) {
        let prefix = await cacheStore.restoreForPrefill(
          newTokens: tokens, limit: boundary, into: cache, scope: scope, prefill: slot.prefill)
        row.promptIndex = prefix.length
        indexed?.synchronize(position: prefix.length)
        let plan =
          prefix.length < boundary
          ? prefix.checkpointPlan(tokens: tokens, imStartId: marker, boundary: boundary) : nil
        let reply = scope == nil ? nil : RecurrentReply(layers: cache, promptCount: tokens.count)
        row.recurrent = RecurrentBatchPrompt(boundary: boundary, plan: plan, reply: reply)
        row.capturesReply = reply != nil
      }
    }

    private func prepareVision(_ row: Row, model vision: any BatchedVisionDecoder) async throws -> (
      Row, Bool
    )? {
      guard let input, input.text.tokens.dim(-1) == tokens.count,
        input.text.tokens.asArray(Int.self) == tokens
      else { return nil }
      let preparation = VisionPrompt.Preparation(
        input: input,
        tokens: tokens,
        model: vision,
        cache: row.cache,
        prefill: parameters.prefill,
        store: cacheStore,
        requestScope: row.scope,
        slot: slot,
        turbo: turbo
      )
      guard let prepared = try await preparation.prepare() else { return nil }
      let output = prepared.output
      row.cache = prepared.cache
      row.visionState = output.state
      row.scope = prepared.reply?.scope
      row.visionDelta = prepared.reply?.delta
      row.capturesReply = turbo == nil && row.capturesReply && prepared.reply != nil
      row.promptIndex = tokens.count
      let first = row.sampler.sample(logits: output.logits[0..., -1, 0...]).item(Int.self)
      row.prefillEnd = Date()
      let needsDecode = row.accept(first)
      if !needsDecode { await row.finish(model: vision, store: cacheStore) }
      return (row, needsDecode)
    }

    private func restoreText(_ row: Row) async {
      let cache = row.cache
      let scope = row.scope
      var reused = 0
      if let turbo, let scope, tokens.count > TurboKVPrecision.compressionStart {
        if let hit = await cacheStore.restoreTurbo(
          newTokens: tokens,
          layers: cache.count,
          scope: scope,
          prefill: slot.prefill,
          precision: turbo)
        {
          row.cache = hit.cache
          reused = hit.count
        }
      } else {
        reused =
          await cacheStore.restore(
            newTokens: tokens, into: cache, scope: scope, prefill: slot.prefill) ?? 0
      }
      if turbo != nil { row.capturesReply = false }
      if reused == tokens.count {
        for layer in row.cache { layer.trim(1) }
        reused -= 1
      }
      row.promptIndex = reused
    }
  }
}
