//
//  DFlashGeneration.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import LMDServing
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashGeneration")

struct DFlashGeneration {
  let request: CachedGeneration
  let target: any DFlashTargetModel
  let draft: DFlashDraftModel
  let batcher: DFlashBatcher?
  let blockSize: Int?
  let limit: Int

  func reply() async throws -> AsyncStream<Generation> {
    let tokenizer = await request.container.tokenizer
    let configuration = await request.container.configuration
    let handler = request.decoder(tokenizer: tokenizer, configuration: configuration)
    let stops = Set(
      stopTokenIDs(
        eosTokenIDs: configuration.eosTokenIds,
        tokenizerEOS: tokenizer.eosTokenId,
        extraEOSTokens: configuration.extraEOSTokens,
        tokenID: tokenizer.convertTokenToId)
    ).union(handler.additionalStopTokenIDs)
    let stream = try await events(stops: Array(stops), tokenizer: tokenizer)
    return dflashGenerationStream(
      stream,
      tokenLimit: limit,
      progress: request.slot.prefill,
      reasoningCounter: request.params.reasoningCounter,
      usage: request.slot.textCounts,
      stopTokenIDs: stops,
      handler: handler)
  }

  private func events(stops: [Int], tokenizer: any MLXLMCommon.Tokenizer) async throws
    -> AsyncStream<DFlashEvent>
  {
    let slot = request.slot
    let report: @Sendable (DFlashUsage) -> Void = { slot.textCounts.reportDFlash($0) }
    let suppressed = Array(request.params.suppressedTokenIDs)
    if let batcher {
      let plan = prompt(tokenizer)
      let stream = try await batcher.generate(
        promptTokens: request.promptTokens,
        maxNewTokens: limit,
        stopTokenIDs: stops,
        suppressTokenIDs: suppressed,
        parameters: request.params,
        prefix: plan?.prefix,
        permit: slot.permit,
        reportUsage: report)
      if let reply = plan?.reply {
        slot.setReplyFinalizer { await reply.cancelAndWait() }
      }
      return stream
    }

    return try DFlashRuntime.generate(
      targetModel: preparedTarget(),
      draftModel: draft,
      promptTokens: request.promptTokens,
      maxNewTokens: limit,
      blockTokens: blockSize,
      stopTokenIDs: stops,
      suppressTokenIDs: suppressed,
      parameters: request.params,
      candidateTrees: !request.config.streamExperts && draft.modelType == "dflash2",
      draftPrefetch: !request.config.streamExperts,
      beforeStep: slot.permit?.beforeNextToken(),
      onStart: { producer in
        slot.setReplyFinalizer {
          producer.cancel()
          await producer.value
        }
      },
      reportUsage: report)
  }

  private func prompt(_ tokenizer: any MLXLMCommon.Tokenizer) -> DFlashPrompt? {
    let tokens = request.promptTokens
    let marker = tokenizer.convertTokenToId("<|im_start|>")
    let turn = marker.flatMap { tokens.lastIndex(of: $0) }
    let boundary = turn.flatMap { $0 > 0 ? $0 : nil } ?? (tokens.count - 1)
    guard boundary > 0 else { return nil }
    return DFlashPrompt(
      store: request.promptCache,
      scope: request.cacheScope,
      prompt: tokens,
      boundary: boundary,
      draft: draft,
      prefill: request.slot.prefill)
  }

  private func preparedTarget() throws -> any DFlashTargetModel {
    if let inkling = target as? Inkling2DFlashTarget {
      return try inkling.request(
        request.lmInput,
        layers: draft.targetLayerIDs,
        blockSize: draft.blockSize,
        prefill: request.params.prefill)
    }
    if let vision = target as? Qwen35VisionDFlashTarget {
      return try vision.request(
        request.lmInput,
        layers: draft.targetLayerIDs,
        prefill: request.params.prefill)
    }
    return target
  }
}
