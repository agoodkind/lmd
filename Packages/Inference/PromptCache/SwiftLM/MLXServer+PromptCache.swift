//
//  MLXServer+PromptCache.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import LMDServing
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "MLXServerPromptCache")

extension MLXServer {
  struct PromptCacheInputs {
    let audio: Bool
    let batchVision: Bool
    let gguf: Bool
    let standardDraft: URL?
    let draft: DraftModelRef?
    let cacheableDraft: Bool
  }

  func makePromptCache(
    container: ModelContainer,
    config: ServerConfig,
    inputs: PromptCacheInputs,
    execution: PromptCacheDisk.Execution
  ) async throws -> PromptCache {
    var execution = execution
    if let directory = inputs.standardDraft, !preemption, !streamExperts,
      !config.isVision, !inputs.audio, !mtp, ctxSize == nil || attentionFormat != nil,
      StandardDraftPrompt.supports(attentionFormat: attentionFormat),
      coreMLPrefillPath == nil, specPrefillDraft == nil, execution.adapterDigest == nil,
      gpuLayers == nil, recurrentSnapshot == .exact, stateFormat == .fp32,
      await container.perform({ type(of: $0.model) == Qwen2Model.self })
    {
      execution.standardDraft = (directory, numDraftTokens)
    }
    if draftModel != nil, !dflash {
      try await validatePairedDraft(inputs, target: container, execution: execution)
    }
    let eligible =
      execution.nativeMTP != nil
      || (!mtp
        && (inputs.cacheableDraft || execution.standardDraft != nil
          || (draftModel == nil && !dflash)))
    guard promptCacheDiskMB > 0, !config.isVision || inputs.batchVision, !inputs.audio, eligible
    else {
      guard recurrentSnapshot == .exact, promptCacheDiskMB == 0 || stateFormat == .fp32 else {
        throw ValidationError("This execution mode cannot save recurrent prompt snapshots on disk.")
      }
      return PromptCache(maxEntries: config.promptCacheEntries)
    }
    let loaded = await container.configuration
    guard case .directory(let modelURL) = loaded.id, loaded.tokenizerSource == nil else {
      throw ValidationError("Disk prompt caching requires a local model with its own tokenizer.")
    }
    let snapshotContext = config.nativeMTPSnapshots ? config.ctxSize : ctxSize
    execution.ggufProjectorURL = await container.perform { $0.ggufProjectorURL }
    let disk = try PromptCacheDisk(
      model: modelURL,
      contextSize: snapshotContext,
      budget: Int64(promptCacheDiskMB) * Self.bytesPerMiB,
      execution: execution)
    return PromptCache(maxEntries: config.promptCacheEntries, disk: disk)
  }

  private func validatePairedDraft(
    _ inputs: PromptCacheInputs,
    target: ModelContainer,
    execution: PromptCacheDisk.Execution
  ) async throws {
    if turboKV || kvBits != nil {
      guard !preemption, ctxSize == nil, !execution.vision, !inputs.audio, !streamExperts,
        !inputs.gguf, mtpAssistantModel == nil, execution.adapterDigest == nil,
        specPrefillDraft == nil,
        let draft = inputs.draft, type(of: draft.model) == Qwen2Model.self,
        await target.perform({ type(of: $0.model) == Qwen2Model.self }),
        promptCacheDiskMB == 0 || execution.standardDraft != nil
      else {
        throw ValidationError(
          "Use two uncapped Qwen2 text checkpoints for a compressed target and native draft.")
      }
    }
    if bf16KV || int8KV, execution.standardDraft == nil {
      throw ValidationError("Use local Qwen2 text checkpoints for paired disk snapshots.")
    }
  }
}
