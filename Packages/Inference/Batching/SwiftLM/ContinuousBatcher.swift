//
//  ContinuousBatcher.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "ContinuousBatcher")

// MARK: - ContinuousBatcher

actor ContinuousBatcher {
  typealias ChatDecoder = @Sendable (ModelContext) -> ChatHandler

  private static let maximumPrefillStep = 128
  /// Rows run one after another without padding. They can also parse tools and reasoning.
  let separateRows: Bool
  private let container: ModelContainer
  private let promptCache: PromptCache
  private let prefillSize: Int
  private let recurrentState: RecurrentStatePrecision
  private let attentionFormat: AttentionCacheFormat?
  private let turbo: TurboKVPrecision?
  private let afterStep: @Sendable (Int) async -> Void
  private let signal = BatchSignal()
  private var active: [Row] = []
  private var running = false
  private(set) var peakBatchSize = 0

  init(
    container: ModelContainer,
    promptCache: PromptCache,
    prefillSize: Int,
    recurrentState: RecurrentStatePrecision = .fp32,
    attentionFormat: AttentionCacheFormat? = nil,
    turbo: TurboKVPrecision? = nil,
    separateRows: Bool = false,
    afterStep: @escaping @Sendable (Int) async -> Void = { _ in await Task.yield() }
  ) {
    self.container = container
    self.promptCache = promptCache
    self.prefillSize = max(1, prefillSize)
    self.recurrentState = recurrentState
    self.attentionFormat = attentionFormat
    self.turbo = turbo
    self.separateRows = separateRows
    self.afterStep = afterStep
  }

  static func supports(
    _ container: ModelContainer,
    recurrentState: RecurrentStatePrecision = .fp32,
    attentionFormat: AttentionCacheFormat? = nil
  ) async -> Bool {
    await container.perform { context in
      let hybrid = RecurrentBatchLayer.supports(context.model)
      let dense =
        context.model is Qwen2Model || context.model is Qwen3Model
        || context.model is any BatchedVisionDecoder
      let stored = (dense || hybrid) && (attentionFormat == .int8 || attentionFormat == .bf16)
      let indexed = (context.model as? Qwen4MoEModel)?.expertStreaming != nil
      guard attentionFormat == nil || stored || indexed,
        recurrentState == .fp32 || hybrid || indexed
      else { return false }
      guard
        context.model is Qwen2Model || context.model is Qwen3Model
          || hybrid || indexed || context.model.usesQwen4VisionTurns
          || context.model is LlamaModel || context.model is any BatchedVisionDecoder
      else { return false }
      if let qwen = context.model as? Qwen25VL, qwen.config.textConfiguration.ropeTraditional {
        return false
      }
      guard case .directory(let directory) = context.configuration.id else { return false }
      let url = directory.appendingPathComponent("generation_config.json")
      if FileManager.default.fileExists(atPath: url.path) {
        do {
          let file = try JSONDecoder().decode(
            GenerationConfigFile.self,
            from: Data(contentsOf: url))
          if file.suppressTokens != nil { return false }
        } catch { return false }
      }
      return (context.model as? SuppressedTokensProviding)?.suppressedTokenIds.isEmpty ?? true
    }
  }

  func generate(
    tokens: [Int],
    limit: Int,
    parameters: GenerateParameters,
    slot: GenerationSlot,
    scope: PromptCacheScope? = nil
  ) async throws -> AsyncStream<Generation>? {
    try await generate(
      tokens: tokens,
      input: nil,
      limit: limit,
      parameters: parameters,
      slot: slot,
      scope: scope)
  }

  func generate(
    tokens: [Int],
    input: LMInput?,
    limit: Int,
    parameters: GenerateParameters,
    slot: GenerationSlot,
    scope requestScope: PromptCacheScope? = nil,
    decoder: ChatDecoder? = nil
  ) async throws -> AsyncStream<Generation>? {
    log.debug("batch.requested")
    guard !tokens.isEmpty, limit > 0, input?.audio == nil,
      parameters.recurrentState == recurrentState,
      parameters.attentionFormat == attentionFormat
    else { return nil }
    if let maxSize = parameters.maxKVSize, tokens.count > maxSize || limit > maxSize - tokens.count
    {
      return nil
    }
    let (stream, continuation) = AsyncStream<Generation>.makeStream()
    let cacheStore = promptCache
    let admission = try await container.perform { [turbo] context in
      try await Admission(
        tokens: tokens,
        input: input,
        limit: limit,
        parameters: parameters,
        slot: slot,
        requestScope: requestScope,
        cacheStore: cacheStore,
        turbo: turbo,
        continuation: continuation,
        decoder: decoder
      ).prepare(context)
    }
    guard let (row, needsDecode) = admission else { return nil }
    guard needsDecode else { return stream }
    slot.setReplyFinalizer { [weak row, container, signal] in
      guard let row, row.cancel() else { return }
      signal.wake()
      await container.perform { context in
        await row.finish(model: context.model, store: cacheStore)
      }
    }
    continuation.onTermination = { [weak row, signal] reason in
      if case .cancelled = reason {
        row?.cancel()
        signal.wake()
      }
    }
    active.append(row)
    signal.wake()
    if !running {
      running = true
      Task { await self.run() }
    }
    return stream
  }

  private func run() async {
    while !active.isEmpty {
      let permits = active.compactMap { $0.isCancelled ? nil : $0.permit }
      let parked = await BatchPermit.suspendedIDs(permits, signal: signal)
      let pending = active.filter { $0.permit?.isSuspended(in: parked) != true || $0.isCancelled }
      if pending.isEmpty {
        await signal.wait()
        continue
      }
      let cacheStore = promptCache
      // Bound padding when one request starts a long prefill during another request's decode.
      let width = separateRows ? prefillSize : min(prefillSize, Self.maximumPrefillStep)
      let (finished, count) = await container.perform { [turbo] context in
        await Self.advance(
          pending,
          context: context,
          cacheStore: cacheStore,
          width: width,
          turbo: turbo)
      }
      peakBatchSize = max(peakBatchSize, count)
      active.removeAll { finished.contains($0.id) }
      if count > 0 { await afterStep(count) }
    }
    running = false
  }

}
