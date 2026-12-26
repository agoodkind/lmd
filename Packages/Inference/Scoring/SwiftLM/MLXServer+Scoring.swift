//
//  MLXServer+Scoring.swift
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
import MLXDecisions
import MLXInferenceCore
import MLXLMCommon
import MLXRerankers

private let log = AppLogger.logger(category: "MLXServerScoring")

extension MLXServer {
  func serveD1(
    _ checkpoint: D1Checkpoint,
    configuration: ModelConfiguration,
    from downloader: any Downloader,
    plan: PartitionPlan?,
    phase: inout LoadPhase
  ) async throws {
    try validateD1Options()
    phase = .mainModelLoad
    let decision: DecisionContainer
    do {
      let tracker = ProgressTracker(modelId: model)
      defer { tracker.finish() }
      let resolved = try await resolve(
        configuration: configuration, from: downloader, useLatest: false
      ) { progress in tracker.printProgress(progress) }
      decision = try await D1ModelLoader.loadContainer(
        resolved: resolved, using: TransformersTokenizerLoader(modelId: model))
    }
    Memory.clearCache()
    if vision, noVision || !decision.capabilities.media.contains(.images) {
      throw ValidationError("Select a D1 checkpoint that accepts images.")
    }
    let media = !noVision && !decision.capabilities.media.isEmpty
    try await serveScoring(
      .d1(decision, context: checkpoint.context),
      plan: plan,
      phase: &phase,
      media: media
    )
  }

  func loadEncoder(
    _ configuration: ModelConfiguration,
    from downloader: any Downloader,
    tracker: ProgressTracker,
    media: Bool,
    speculative: Bool
  ) async throws -> ScoringBackend {
    guard !media, !speculative, inference.coreMLPrefillPath == nil,
      inference.adapter == nil, inference.kvBits == nil, inference.attentionFormat == nil,
      inference.activeKVDiskMB == nil,
      inference.recurrentSnapshot == .exact, inference.stateFormat == .fp32
    else {
      throw ValidationError("Use text-only encoder reranking without generation options.")
    }
    let reranker = try await RerankerModelFactory.shared.loadContainer(
      from: downloader,
      using: TransformersTokenizerLoader(modelId: tracker.modelId),
      configuration: configuration
    ) { progress in tracker.printProgress(progress) }
    return .encoder(reranker)
  }

  func serveScoring(
    _ backend: ScoringBackend,
    plan: PartitionPlan?,
    phase: inout LoadPhase,
    media: Bool = false,
    slots: Int = 1
  ) async throws {
    let config = await serverConfig(loadedAsVision: media, mtpDrafter: nil)
    try await serve(
      makeRouter(),
      config: config,
      backend: backend,
      semaphore: AsyncSemaphore(limit: slots),
      stats: ServerStats(),
      partitionPlan: plan,
      phase: &phase
    )
  }
}
