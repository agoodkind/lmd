//
//  MLXServer+Batching.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import DFlash
import LMDServing
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "MLXServerBatching")

extension MLXServer {
  func supportsVisionBatching(_ container: ModelContainer, loadedAsVision: Bool) async throws
    -> Bool
  {
    guard loadedAsVision else { return false }
    let batched = await container.perform { $0.model is any BatchedVisionDecoder }
    let supported = batched ? await ContinuousBatcher.supports(container) : false
    if !supported, !dflash, inference.attentionFormat != nil || inference.kvBits != nil || turboKV {
      throw ValidationError(
        "Compressed vision requires a decoder with independent rotary positions.")
    }
    return supported
  }

  func makeContinuousBatcher(
    container: ModelContainer,
    promptCache: PromptCache,
    config: ServerConfig,
    batchVision: Bool,
    audioEnabled: Bool
  ) async -> ContinuousBatcher? {
    guard
      await supportsContinuousBatching(
        container, batchVision: batchVision, audioEnabled: audioEnabled)
    else {
      return nil
    }
    return ContinuousBatcher(
      container: container,
      promptCache: promptCache,
      prefillSize: config.prefillSize,
      recurrentState: inference.stateFormat,
      attentionFormat: inference.attentionFormat,
      turbo: config.turboKV ? config.turboKVPrecision : nil,
      separateRows: await container.perform { $0.model.usesQwen4VisionTurns })
  }

  func makeNativeMTPBatcher(container: ModelContainer, config: ServerConfig) async
    -> NativeMTPBatcher?
  {
    guard parallel > 1, config.numMtpTokens == 1, let head = config.mtpDrafter,
      mtpAssistantModel == nil, !config.isVision,
      await head.perform({ $0.model is Qwen35MTPDraftModel })
    else { return nil }
    return NativeMTPBatcher(
      target: container, head: head, turbo: config.turboKV ? config.turboKVPrecision : nil)
  }

  func makeDFlashBatcher(
    target: (any DFlashTargetModel)?,
    draft: DFlashDraftModel?,
    config: ServerConfig
  ) -> DFlashBatcher? {
    guard let batchTarget = target as? any DFlashBatchTargetModel,
      let draft, draft.modelType == "dflash2"
    else { return nil }
    return DFlashBatcher(
      targetModel: batchTarget,
      draftModel: draft,
      blockTokens: dflashBlockSize,
      prefillSize: config.prefillSize,
      candidateTrees: streamExperts)
  }

  func makeSpeculativeBatcher(
    container: ModelContainer,
    draft: DraftModelRef?,
    config: ServerConfig,
    audioEnabled: Bool
  ) async -> SpeculativeBatcher? {
    guard parallel > 1 || inference.preemption, !audioEnabled, !config.isVision, !mtp, !dflash,
      !streamExperts,
      let draft, await SpeculativeBatcher.supports(container: container, draft: draft)
    else { return nil }
    return SpeculativeBatcher(
      container: container,
      draft: draft,
      numDraftTokens: numDraftTokens,
      prefillSize: config.prefillSize,
      attentionFormat: inference.attentionFormat,
      turbo: config.turboKV ? config.turboKVPrecision : nil)
  }
}
