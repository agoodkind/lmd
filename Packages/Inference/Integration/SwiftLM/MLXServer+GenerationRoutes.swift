//
//  MLXServer+GenerationRoutes.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import Hummingbird
import LMDModels
import LMDServing
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "MLXServerGenerationRoutes")

extension MLXServer {
  struct GenerationInputs {
    let container: ModelContainer
    let execution: PromptCacheDisk.Execution
    let audio: Bool
    let batchVision: Bool
    let gguf: GGUFModelInfo?
    let draft: DraftModelRef?
    let dflashModel: DFlashDraftModel?
    let dflashTarget: (any DFlashTargetModel)?

    var cacheableDraft: Bool {
      dflashModel?.modelType == "dflash2" && dflashTarget is Qwen4MoEModel
    }
  }

  struct GenerationStatus: Sendable {
    let promptCache: PromptCache
    let capabilities: ReasoningCapabilities?
    let coreMLPrefill: CoreMLPrefill?
    let batcher: ContinuousBatcher?
    let speculativeBatcher: SpeculativeBatcher?
    let dflashBatcher: DFlashBatcher?

    var peakBatchSize: Int {
      get async {
        let ordinary = await batcher?.peakBatchSize ?? 0
        let speculative = await speculativeBatcher?.peakBatchSize ?? 0
        let dflash = await dflashBatcher?.peakBatchSize ?? 0
        return max(ordinary, speculative, dflash)
      }
    }
  }

  func registerGenerationRoutes(
    on router: Router<ConnectionRequestContext>,
    config: ServerConfig,
    semaphore: AsyncSemaphore,
    stats: ServerStats,
    inputs: GenerationInputs
  ) async throws -> GenerationStatus {
    let status = try await generationStatus(config: config, inputs: inputs)
    let container = inputs.container
    let draft = inputs.draft
    let dflashTarget = inputs.dflashTarget
    let dflashModel = inputs.dflashModel
    let count = numDraftTokens
    registerPromptCacheRoutes(router, cache: status.promptCache)
    registerTokenizerRoutes(router, container: container)
    registerCompletionRoutes(
      router,
      paths: ChatEndpoint.allCases.map(\.rawValue),
      bodyLimit: config.unlimitedOCR ? UnlimitedOCRBase.maximumRequestBytes : nil
    ) { [dflashBlockSize] request, body, channel in
      try await handleChatCompletion(
        request: request,
        bodyData: body,
        config: config,
        container: container,
        semaphore: semaphore,
        stats: stats,
        promptCache: status.promptCache,
        batcher: status.batcher,
        speculativeBatcher: status.speculativeBatcher,
        coreMLPrefill: status.coreMLPrefill,
        draftModelRef: draft,
        numDraftTokens: count,
        dflashModel: dflashModel,
        dflashBlockSize: dflashBlockSize,
        dflashTargetModel: dflashTarget,
        dflashBatcher: status.dflashBatcher,
        channel: channel)
    }
    registerCompletionRoutes(router, paths: ["/v1/completions"]) { request, body, channel in
      try await handleTextCompletion(
        request: request,
        bodyData: body,
        config: config,
        container: container,
        semaphore: semaphore,
        stats: stats,
        promptCache: status.promptCache,
        batcher: status.batcher,
        speculativeBatcher: status.speculativeBatcher,
        coreMLPrefill: status.coreMLPrefill,
        draftModelRef: draft,
        numDraftTokens: count,
        channel: channel)
    }
    return status
  }

  private func generationStatus(config: ServerConfig, inputs: GenerationInputs) async throws
    -> GenerationStatus
  {
    let container = inputs.container
    let promptCache = try await makePromptCache(config: config, inputs: inputs)
    let coreMLPrefill = try await loadCoreMLPrefill(container)
    let batcher = await makeContinuousBatcher(
      container: container,
      promptCache: promptCache,
      config: config,
      batchVision: inputs.batchVision,
      audioEnabled: inputs.audio)
    let dflashBatcher = makeDFlashBatcher(
      target: inputs.dflashTarget, draft: inputs.dflashModel, config: config)
    let speculativeBatcher = await makeSpeculativeBatcher(
      container: container, draft: inputs.draft, config: config, audioEnabled: inputs.audio)
    let capabilities = ReasoningCapabilities.measure(
      await container.tokenizer,
      thinking: config.thinking,
      defaultEffort: config.defaultReasoningEffort,
      forced: config.reasoningEffort)
    return GenerationStatus(
      promptCache: promptCache,
      capabilities: capabilities,
      coreMLPrefill: coreMLPrefill,
      batcher: batcher,
      speculativeBatcher: speculativeBatcher,
      dflashBatcher: dflashBatcher)
  }

  private func loadCoreMLPrefill(_ container: ModelContainer) async throws -> CoreMLPrefill? {
    guard let path = inference.coreMLPrefillPath else { return nil }
    return try await CoreMLPrefill.load(url: URL(filePath: path), container: container)
  }
}
