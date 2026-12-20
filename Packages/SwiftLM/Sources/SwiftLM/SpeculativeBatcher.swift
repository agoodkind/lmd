//
//  SpeculativeBatcher.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "SpeculativeBatcher")

// MARK: - SpeculativeBatcher

/// Standard draft-model speculation for dense decoders. Each request owns its
/// target and draft caches. A verifier invocation processes every ready row.
actor SpeculativeBatcher {
  struct Step: Sendable {
    let proposed: [Int]
    let accepted: [Int]
  }

  private let container: ModelContainer
  private let draft: DraftModelRef
  private let numDraftTokens: Int
  private let prefillSize: Int
  private let attentionFormat: AttentionCacheFormat?
  private let turbo: TurboKVPrecision?
  private(set) var compressedTargetRows = 0
  private let afterStep: @Sendable (Step) async -> Void
  private let signal = BatchSignal()
  private var active: [Row] = []
  private var running = false
  private(set) var peakBatchSize = 0

  init(
    container: ModelContainer,
    draft: DraftModelRef,
    numDraftTokens: Int,
    prefillSize: Int,
    attentionFormat: AttentionCacheFormat? = nil,
    turbo: TurboKVPrecision? = nil,
    afterStep: @escaping @Sendable (Step) async -> Void = { _ in await Task.yield() }
  ) {
    self.container = container
    self.attentionFormat = attentionFormat
    self.turbo = turbo
    self.draft = draft
    self.numDraftTokens = numDraftTokens
    self.prefillSize = max(1, prefillSize)
    self.afterStep = afterStep
  }

  private static func vocabulary(_ model: any LanguageModel) -> Int? {
    switch model {
    case let model as Qwen2Model: return model.vocabularySize
    case let model as Qwen3Model: return model.vocabularySize
    case let model as LlamaModel: return model.vocabularySize
    default: return nil
    }
  }

  static func supports(container: ModelContainer, draft: DraftModelRef) async -> Bool {
    guard await ContinuousBatcher.supports(container),
      let draftSize = vocabulary(draft.model)
    else { return false }
    return await container.perform { context in vocabulary(context.model) == draftSize }
  }

  private static func caches(
    context: ModelContext,
    draft: DraftModelRef,
    parameters: GenerateParameters,
    turbo: TurboKVPrecision?,
    bounds: (tokens: [Int], limit: Int)
  ) throws -> ([KVCache], [KVCache])? {
    let (tokens, limit) = bounds
    guard let size = Self.vocabulary(context.model), size == Self.vocabulary(draft.model),
      tokens.allSatisfy({ (0..<size).contains($0) })
    else { return nil }
    let targetCache = try context.model.newCache(parameters: parameters)
    let draftCache = try draft.model.newCache(
      parameters: StandardDraftPrompt.draftSettings(parameters))
    if turbo != nil || parameters.kvBits != nil {
      guard type(of: context.model) == Qwen2Model.self, type(of: draft.model) == Qwen2Model.self,
        parameters.maxKVSize == nil, draftCache.allSatisfy({ type(of: $0) == KVCacheSimple.self })
      else { return nil }
      if let bits = parameters.kvBits, AffinePromptLayout(cache: targetCache, bits: bits) == nil {
        return nil
      }
    }
    // Never let verification rotate away history that a rejected suffix would need.
    let maximumPrefix = tokens.count + limit - 1
    guard !targetCache.isEmpty, !draftCache.isEmpty,
      (targetCache + draftCache).allSatisfy({ layer in
        if let packed = layer as? QuantizedKVCache {
          return packed.bits == parameters.kvBits && packed.isTrimmable(after: maximumPrefix)
        }
        if let format = parameters.attentionFormat {
          return (layer as? StoredAttentionCache)?.format == format
            && layer.isTrimmable(after: maximumPrefix)
        }
        return (type(of: layer) == KVCacheSimple.self || type(of: layer) == RotatingKVCache.self)
          && layer.isTrimmable(after: maximumPrefix)
      })
    else { return nil }

    return (targetCache, draftCache)
  }

  func generate(
    tokens: [Int],
    limit: Int,
    parameters: GenerateParameters,
    permit: BatchPermit? = nil,
    store: PromptCache? = nil,
    scope: PromptCacheScope? = nil,
    prefill: PrefillState? = nil
  ) async throws -> AsyncStream<Generation>? {
    log.debug("batch.requested")
    guard numDraftTokens > 0, !tokens.isEmpty, limit > 0,
      limit <= Int(Int32.max) - tokens.count,
      parameters.kvCache == nil, parameters.kvScheme == nil,
      parameters.kvBits == nil || (turbo == nil && attentionFormat == nil),
      !parameters.usesHistoryPenalty, parameters.attentionFormat == attentionFormat,
      StandardDraftPrompt.supports(attentionFormat: attentionFormat)
    else { return nil }
    if let capacity = parameters.maxKVSize, tokens.count + limit > capacity { return nil }
    let (stream, output) = AsyncStream<Generation>.makeStream()
    let admitted = try await container.perform { [draft, turbo, numDraftTokens] context -> Row? in
      guard
        let (targetCache, draftCache) = try Self.caches(
          context: context,
          draft: draft,
          parameters: parameters,
          turbo: turbo,
          bounds: (tokens, limit))
      else { return nil }
      var prefix = 0
      if let store, let scope, let prefill, await store.hasStandardDraft {
        prefix =
          try await StandardDraftPrompt(
            input: LMInput(tokens: MLXArray(tokens)),
            tokens: tokens,
            target: context.model,
            targetCache: targetCache,
            draft: draft.model,
            parameters: parameters,
            draftTokens: numDraftTokens,
            store: store,
            scope: turbo?.scope(scope) ?? scope,
            prefill: prefill
          ).preparePrefix(draftCache: draftCache) ?? 0
      }
      return Row(
        context: context,
        prompt: tokens,
        prefix: prefix,
        limit: limit,
        parameters: parameters,
        target: targetCache,
        draft: draftCache,
        output: output,
        permit: permit)
    }
    guard let row = admitted else { return nil }
    try Task.checkCancellation()
    enqueue(row, output: output)
    return stream
  }

  private func enqueue(_ row: Row, output: AsyncStream<Generation>.Continuation) {
    log.debug("batch.enqueued")
    output.onTermination = { [weak row, signal] reason in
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
  }

  private func run() async {
    while !active.isEmpty {
      active.removeAll { $0.cancelled }
      guard !active.isEmpty else { break }
      let parked = await BatchPermit.suspendedIDs(active.compactMap(\.permit), signal: signal)
      let rows = active.filter { $0.permit?.isSuspended(in: parked) != true }
      if rows.isEmpty {
        await signal.wait()
        continue
      }
      let step = await container.perform { [draft, numDraftTokens, prefillSize, turbo] context in
        Self.advance(
          rows: rows,
          target: context.model,
          draft: draft.model,
          sizes: (numDraftTokens, prefillSize),
          turbo: turbo)
      }
      compressedTargetRows = max(
        compressedTargetRows,
        rows.filter { row in
          row.target.contains { layer in
            layer is QuantizedKVCache || (layer as? TurboQuantKVCache)?.isCompressed == true
          }
            && row.draft.allSatisfy { type(of: $0) == KVCacheSimple.self }
        }.count)
      peakBatchSize = max(peakBatchSize, step.proposed.count)
      active.removeAll { $0.cancelled || $0.finished }
      await afterStep(step)
    }
    running = false
  }

  private static func advance(
    rows: [Row],
    target: any LanguageModel,
    draft: any LanguageModel,
    sizes: (width: Int, chunk: Int),
    turbo: TurboKVPrecision?
  ) -> Step {
    // Keep the last prompt token as the first verifier input. Later rounds
    // begin with the last target draw that neither cache has consumed yet.
    let pending = rows.filter(\.needsPrefill)
    if !pending.isEmpty {
      let inputs = pending.map { $0.nextPrefix(chunk: sizes.chunk) }
      _ = evaluate(target, inputs: inputs, caches: pending.map(\.target))
      _ = evaluate(draft, inputs: inputs, caches: pending.map(\.draft))
      eval(pending.flatMap { $0.target + $0.draft })
      for row in pending { row.reportPrefix() }
    }
    let ready = rows.filter { !$0.needsPrefill && !$0.cancelled }
    guard !ready.isEmpty else { return Step(proposed: [], accepted: []) }

    func packCommitted(_ row: Row) {
      guard let turbo, let first = row.target.first, type(of: first) == KVCacheSimple.self,
        first.offset > TurboKVPrecision.compressionStart
      else { return }
      _ = maybeTurboQuantizeKVCache(
        cache: &row.target,
        keyBits: turbo.keyBits,
        valueBits: turbo.valueBits,
        quantizedKVStart: TurboKVPrecision.compressionStart,
        mseEightBitKeys: turbo.keyBits == UInt8.bitWidth)
      for case let layer as TurboQuantKVCache in row.target { layer.compressRawCache() }
    }
    ready.forEach(packCommitted)
    for _ in 0..<sizes.width {
      let live = ready.filter(\.canPropose)
      if live.isEmpty { break }
      let inputs = live.map { $0.draftInput() }
      let logits = evaluate(draft, inputs: inputs, caches: live.map(\.draft))
      let choices = live.indices.map { index in
        live[index].draftSampler.sample(
          logits: logits[index..<(index + 1), inputs[index].count - 1, 0...])
      }
      for (row, id) in zip(live, concatenated(choices).asArray(Int.self)) {
        row.proposals.append(id)
      }
    }

    let verifying = ready.filter { !$0.cancelled }
    guard !verifying.isEmpty else { return Step(proposed: [], accepted: []) }
    let blocks = verifying.map { [$0.anchor] + $0.proposals }
    let logits = evaluate(target, inputs: blocks, caches: verifying.map(\.target))
    eval(logits)
    let accepted = verifying.indices.map { row in
      verifying[row].verify(logits: logits[row..<(row + 1)])
    }
    verifying.forEach(packCommitted)
    return Step(proposed: blocks.map { $0.count - 1 }, accepted: accepted)
  }

  // Keep all verification positions. ContinuousBatcher.evaluate only needs the
  // last valid position of each row and discards the other logits.
  private static func evaluate(
    _ model: any LanguageModel, inputs: [[Int]], caches: [[KVCache]]
  ) -> MLXArray {
    let lengths = inputs.map(\.count)
    let width = lengths.max() ?? 0
    let layers: [KVCache] = caches[0].indices.map { layer in
      BatchLayer(rows: caches.map { $0[layer] }, lengths: lengths)
    }
    let padded = inputs.flatMap { row in
      row.map(Int32.init) + [Int32](repeating: 0, count: width - row.count)
    }
    return model(MLXArray(padded, [inputs.count, width]), cache: layers)
  }
}
