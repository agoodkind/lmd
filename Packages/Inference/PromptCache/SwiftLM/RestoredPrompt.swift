//
//  RestoredPrompt.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import os

private let log = AppLogger.logger(category: "RestoredPrompt")

/// One generation request owns these layers until its reply finalizer saves the cache.
final class RestoredPrompt {
  private static let warned = OSAllocatedUnfairLock(initialState: false)
  let request: CachedGeneration
  let parameters: GenerateParameters
  let scope: PromptCacheScope
  let state: LMOutput.State?
  let suspensionSlot: GenerationSlot?
  let skipCache: Bool
  let snapshotLayers: [KVCache]
  let hybridBoundary: Int?
  let rotatingBoundary: Int?
  let hasRotatingLayer: Bool
  private(set) var cache: [KVCache]
  private(set) var selection: (runs: [Range<Int>], skipped: Int)?
  private(set) var prefix = 0
  private var plan: PromptCache.CheckpointPlan?
  private var start: Int?

  init(request: CachedGeneration, context: ModelContext) async throws {
    self.request = request
    var params = request.params
    let (turbo, baseScope) = try request.config.prepareTurbo(
      parameters: &params,
      scope: request.cacheScope
    )
    parameters = params
    let layers = try context.model.newCache(parameters: params)
    cache = layers
    if turbo != nil, let configuration = params.kvCache {
      Self.checkCompression(layers, configuration: configuration)
    }

    let turnID = context.tokenizer.convertTokenToId("<|im_start|>")
    let indexed = context.model is Qwen4MoEModel || context.model.usesQwen4VisionTurns
    let qwen = indexed ? Qwen4PromptState(layers) : nil
    let policy = request.reusePolicy(
      context.model, layers: qwen?.layers ?? layers, turnID: turnID)
    scope = policy.affine?.scope(baseScope) ?? baseScope
    state = policy.state
    skipCache = policy.skip
    suspensionSlot = request.suspensionSlot(for: context.model)
    snapshotLayers = qwen?.layers ?? layers
    hasRotatingLayer = layers.contains { $0 is RotatingKVCache }
    if policy.skip || request.draftModelRef != nil || request.config.mtp || request.config.turboKV {
      hybridBoundary = nil
      rotatingBoundary = nil
    } else {
      hybridBoundary = request.hybridBoundary(
        layers: snapshotLayers,
        turnID: turnID,
        indexed: qwen != nil
      )
      if hybridBoundary == nil, hasRotatingLayer {
        rotatingBoundary = rotatingCacheBoundary(
          promptTokens: request.promptTokens,
          turnStartIds: [context.tokenizer.convertTokenToId("<|turn>"), turnID]
        )
      } else {
        rotatingBoundary = nil
      }
    }
    try await restore(turbo: turbo, qwen: qwen, turnID: turnID)
  }

  private static func checkCompression(_ layers: [KVCache], configuration: KVCacheConfiguration) {
    let report = kvCacheRuntimeReport(cache: layers, configuration: configuration)
    guard report.pendingLayerCount == 0, report.compressedLayerCount == 0 else { return }
    warned.withLock { issued in
      guard !issued else { return }
      issued = true
      log.notice("cache.unsupported TurboQuant cannot compress this model's cache layers.")
    }
  }

  private func restore(turbo: TurboKVPrecision?, qwen: Qwen4PromptState?, turnID: Int?) async throws
  {
    let tokens = request.promptTokens
    let store = request.promptCache
    let prefill = request.slot.prefill
    var hybrid: PromptCache.HybridPrefix?
    if let boundary = hybridBoundary {
      let match = await store.restoreForPrefill(
        newTokens: tokens,
        limit: boundary,
        into: snapshotLayers,
        scope: scope,
        prefill: prefill
      )
      hybrid = match
      start = match.length
      qwen?.synchronize(position: match.length)
    } else if !skipCache, rotatingBoundary == nil, request.draftModelRef == nil {
      if let turbo, tokens.count > TurboKVPrecision.compressionStart,
        cache.allSatisfy({ type(of: $0) == KVCacheSimple.self })
      {
        if let hit = await store.restoreTurbo(
          newTokens: tokens,
          layers: cache.count,
          scope: scope,
          prefill: prefill,
          precision: turbo
        ) {
          cache = hit.cache
          start = hit.count
        }
      } else {
        start = await store.restore(newTokens: tokens, into: cache, scope: scope, prefill: prefill)
      }
    }
    // A Core ML prefill does not supply a reusable recurrent checkpoint.
    prefix = max(start ?? 0, min(request.protected, hybridBoundary ?? 0))
    if start == nil, !skipCache, rotatingBoundary == nil, request.draftModelRef == nil {
      start = try request.coreMLPrefill?.apply(tokens: tokens, cache: cache)
    }
    if let sparse = request.config.sparse, !request.hasMedia, parameters.kvBits == nil {
      selection = try await sparse.select(
        tokens: tokens,
        protected: request.protected,
        restored: prefix,
        seed: parameters.seed,
        step: request.config.prefillSize
      )
    }
    if let boundary = hybridBoundary {
      plan = hybrid?.checkpointPlan(
        tokens: tokens,
        imStartId: turnID,
        boundary: selection == nil ? boundary : prefix
      )
    }
  }

  func preparePrefix(_ prefill: (LMInput) async throws -> Void) async throws -> LMInput {
    if let plan {
      if plan.start < plan.boundary {
        try await plan.prefillHybridSegments(
          text: request.lmInput.text,
          promptTokens: request.promptTokens,
          cache: snapshotLayers,
          promptCache: request.promptCache,
          scope: scope,
          slot: request.slot,
          prefill: prefill
        )
      }
      return LMInput(text: sliceText(request.lmInput.text, from: plan.boundary))
    }
    if let boundary = rotatingBoundary {
      return try await prepareRotating(boundary, prefill: prefill)
    }
    guard let start else { return request.lmInput }
    return LMInput(text: sliceText(request.lmInput.text, from: replayPosition(start)))
  }

  private func prepareRotating(_ boundary: Int, prefill: (LMInput) async throws -> Void)
    async throws
    -> LMInput
  {
    let tokens = request.promptTokens
    let restored = await request.promptCache.restore(
      newTokens: tokens,
      into: cache,
      scope: scope,
      prefill: request.slot.prefill
    )
    var position = replayPosition(restored ?? 0)
    if position < boundary {
      try await prefill(
        LMInput(text: sliceText(request.lmInput.text, from: position, to: boundary))
      )
      try request.slot.checkGenerationStorage()
      await request.promptCache.save(tokens: Array(tokens[..<boundary]), cache: cache, scope: scope)
      position = replayPosition(boundary)
    }
    return LMInput(text: sliceText(request.lmInput.text, from: position))
  }

  // A full hit still needs one forward pass to predict the next token.
  private func replayPosition(_ position: Int) -> Int {
    guard position >= request.promptTokens.count else { return position }
    for layer in cache { layer.trim(1) }
    return request.promptTokens.count - 1
  }
}

// MARK: - CachedGeneration

extension CachedGeneration {
  struct ReusePolicy {
    let affine: AffinePromptLayout?
    let state: LMOutput.State?
    let skip: Bool
  }

  var hasMedia: Bool {
    lmInput.image != nil || lmInput.video != nil || lmInput.audio != nil
  }

  func reusePolicy(_ model: any LanguageModel, layers: [KVCache], turnID: Int?)
    -> ReusePolicy
  {
    let vision = model is any VLMModel
    let hybrid =
      (isQwenHybridVLM(model) || model.usesQwen4VisionTurns)
      && draftModelRef == nil && !config.mtp && !config.turboKV
      && hybridCacheBoundary(promptTokens: promptTokens, imStartId: turnID, cache: layers) != nil
    let safe = hybrid || (model is MLXVLM.Gemma4 && !config.mtp)
    let affine: AffinePromptLayout?
    if params.kvBits != nil, !vision, !model.capabilities.contains(.blockDiffusion),
      draftModelRef == nil, !config.mtp, config.sparse == nil, coreMLPrefill == nil
    {
      affine = AffinePromptLayout(cache: layers, bits: params.kvBits)
    } else {
      affine = nil
    }
    let skip =
      config.unlimitedOCR || config.indexedTextFamily != nil || config.mtpDrafter != nil
      || params.usesHistoryPenalty
      || shouldSkipPromptCache(
        isMultimodalRequest: hasMedia,
        kvBitsSet: params.kvBits != nil && affine == nil,
        isVLM: vision,
        vlmTextCacheSafe: safe
      )
    var state: LMOutput.State?
    if hybrid, !(model is Qwen4MoE) {
      state =
        model.streamedVisionDecoder == nil
        ? textOnlyContinuationState() : Qwen4MoEVisionModel.textContinuationState
    }
    return ReusePolicy(affine: affine, state: state, skip: skip)
  }

  func hybridBoundary(layers: [KVCache], turnID: Int?, indexed: Bool) -> Int? {
    if let turn = hybridCacheBoundary(promptTokens: promptTokens, imStartId: turnID, cache: layers)
    {
      return turn
    }
    guard promptTokens.count > 1,
      indexed || (config.sparse != nil && layers.contains(where: \.recurrentPromptState))
    else { return nil }
    return promptTokens.count - 1
  }

  func suspensionSlot(for model: any LanguageModel) -> GenerationSlot? {
    guard slot.permit != nil, model is any LLMModel, !(model is any VLMModel),
      !config.isVision, !hasMedia, !config.streamExperts, !config.turboKV, !config.mtp,
      config.sparse == nil, coreMLPrefill == nil, draftModelRef == nil,
      !model.capabilities.contains(.blockDiffusion)
    else { return nil }
    return slot
  }
}
