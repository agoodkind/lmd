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
  func cacheExecution(vision: Bool, adapterDigest: String?) -> PromptCacheDisk.Execution {
    var execution = PromptCacheDisk.Execution(recurrentSnapshot: inference.recurrentSnapshot)
    execution.vision = vision
    execution.streamExperts = streamExperts
    execution.adapterDigest = adapterDigest
    execution.coreMLPrefill = inference.coreMLPrefillPath.map { URL(filePath: $0) }
    execution.stateFormat = inference.stateFormat
    execution.attentionFormat = inference.attentionFormat
    return execution
  }

  func makePromptCache(config: ServerConfig, inputs: GenerationInputs) async throws -> PromptCache {
    let container = inputs.container
    var execution = inputs.execution
    if inference.promptCacheDiskMB > 0, let directory = inputs.draft?.snapshotDirectory,
      !inference.preemption, !streamExperts,
      !config.isVision, !inputs.audio, !mtp, ctxSize == nil || inference.attentionFormat != nil,
      StandardDraftPrompt.supports(attentionFormat: inference.attentionFormat),
      inference.coreMLPrefillPath == nil, inference.specPrefillDraft == nil,
      execution.adapterDigest == nil,
      gpuLayers == nil, inference.recurrentSnapshot == .exact, inference.stateFormat == .fp32,
      await container.perform({ type(of: $0.model) == Qwen2Model.self })
    {
      execution.standardDraft = (directory, numDraftTokens)
    }
    if draftModel != nil, !dflash {
      try await validatePairedDraft(inputs, execution: execution)
    }
    let eligible =
      execution.nativeMTP != nil
      || (!mtp
        && (inputs.cacheableDraft || execution.standardDraft != nil
          || (draftModel == nil && !dflash)))
    guard inference.promptCacheDiskMB > 0, !config.isVision || inputs.batchVision, !inputs.audio,
      eligible
    else {
      guard inference.recurrentSnapshot == .exact,
        inference.promptCacheDiskMB == 0 || inference.stateFormat == .fp32
      else {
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
      budget: Int64(inference.promptCacheDiskMB) * Self.bytesPerMiB,
      execution: execution)
    return PromptCache(maxEntries: config.promptCacheEntries, disk: disk)
  }

  private func validatePairedDraft(
    _ inputs: GenerationInputs,
    execution: PromptCacheDisk.Execution
  ) async throws {
    if turboKV || inference.kvBits != nil {
      guard !inference.preemption, ctxSize == nil, !execution.vision, !inputs.audio, !streamExperts,
        !inputs.gguf, mtpAssistantModel == nil, execution.adapterDigest == nil,
        inference.specPrefillDraft == nil,
        let draft = inputs.draft, type(of: draft.model) == Qwen2Model.self,
        await inputs.container.perform({ type(of: $0.model) == Qwen2Model.self }),
        inference.promptCacheDiskMB == 0 || execution.standardDraft != nil
      else {
        throw ValidationError(
          "Use two uncapped Qwen2 text checkpoints for a compressed target and native draft.")
      }
    }
    if inference.bf16KV || inference.int8KV, execution.standardDraft == nil {
      throw ValidationError("Use local Qwen2 text checkpoints for paired disk snapshots.")
    }
  }
}
