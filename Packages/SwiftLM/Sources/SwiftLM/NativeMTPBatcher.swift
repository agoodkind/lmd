//
//  NativeMTPBatcher.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "NativeMTPBatcher")

// MARK: - NativeMTPBatcher

/// Each row owns the prediction cache for its committed prefix.
/// The target verifies the pending proposals for all ready rows in one forward.
actor NativeMTPBatcher {
  // Only the serialized model context reads and updates these MLX buffers.
  private final class Entry: @unchecked Sendable {
    let row: SpeculativeBatcher.Row
    var prompt: [Int]
    var prediction: MTPDrafterState
    var boundaryHidden: MLXArray?

    init(row: SpeculativeBatcher.Row, prompt: [Int], prediction: MTPDrafterState) {
      self.row = row
      self.prompt = prompt
      self.prediction = prediction
    }
  }

  private let target: ModelContainer
  private let head: MTPDrafterContainer
  private let turbo: TurboKVPrecision?
  private let afterStep: @Sendable ([Int]) async -> Void
  private var active = [Entry]()
  private var running = false
  private(set) var peakVerificationRows = 0
  private(set) var peakPackedRows = 0

  init(
    target: ModelContainer,
    head: MTPDrafterContainer,
    turbo: TurboKVPrecision? = nil,
    afterStep: @escaping @Sendable ([Int]) async -> Void = { _ in await Task.yield() }
  ) {
    self.target = target
    self.head = head
    self.turbo = turbo
    self.afterStep = afterStep
  }

  private func supports(_ parameters: GenerateParameters, count: Int, limit: Int) -> Bool {
    guard count > 0, limit > 0, count <= Int(Int32.max) - limit,
      parameters.supportsContinuousBatching, parameters.recurrentState == .fp32,
      parameters.maxKVSize.map({ count + limit <= $0 }) ?? true
    else { return false }
    return turbo == nil
      || (parameters.kvBits == nil && parameters.attentionFormat == nil
        && parameters.maxKVSize == nil)
  }

  func generate(
    tokens: [Int],
    limit: Int,
    parameters: GenerateParameters,
    store: PromptCache? = nil,
    scope: PromptCacheScope? = nil,
    prefill: PrefillState? = nil
  ) async throws -> AsyncStream<Generation>? {
    log.debug("batch.requested")
    guard supports(parameters, count: tokens.count, limit: limit) else { return nil }
    let (stream, output) = AsyncStream<Generation>.makeStream()
    let entry = try await target.perform { [head, turbo] context -> Entry? in
      guard context.model is Qwen35TextModel || context.model is Qwen35Model else { return nil }
      var settings = parameters
      // The complete request fits the declared context, including the last verification.
      settings.maxKVSize = nil
      let cache = try context.model.newCache(parameters: settings)
      guard !cache.isEmpty,
        cache.allSatisfy({ layer in
          layer is KVCacheSimple || layer is StoredAttentionCache || layer is MambaCache
        })
      else { return nil }
      try (context.model as? Qwen35Model)?.expertStreaming?.throwIfFailed()
      let row = SpeculativeBatcher.Row(
        context: context,
        prompt: tokens,
        prefix: 0,
        limit: limit,
        parameters: settings,
        target: cache,
        draft: [],
        output: output,
        permit: nil)
      return try await head.perform { draft -> Entry? in
        guard let model = draft.model as? Qwen35MTPDraftModel else { return nil }
        try model.validateCompatibility(with: context.model)
        let state = model.makeState(parameters: nil)
        let entry = Entry(row: row, prompt: tokens, prediction: state)
        if let store, let scope, let prefill,
          let prefix = try await NativeMTPPrompt(
            input: LMInput(tokens: MLXArray(tokens)),
            tokens: tokens,
            target: context.model,
            targetCache: cache,
            drafter: model,
            parameters: settings,
            blockSize: 1,
            components: .init(),
            store: store,
            scope: turbo?.scope(scope) ?? scope,
            prefill: prefill
          ).preparePrefix()
        {
          entry.prompt = Array(tokens.dropFirst(prefix.length))
          entry.boundaryHidden = prefix.hidden
          entry.prediction = MTPDrafterState(
            cache: prefix.assistant, nextPosition: prefix.length - 1)
        }
        return entry
      }
    }
    guard let entry else { return nil }
    try Task.checkCancellation()
    enqueue(entry, output: output)
    return stream
  }

  private func enqueue(_ entry: Entry, output: AsyncStream<Generation>.Continuation) {
    log.debug("batch.enqueued")
    output.onTermination = { [weak entry] reason in
      if case .cancelled = reason { entry?.row.cancel() }
    }
    active.append(entry)
    if !running {
      running = true
      Task { await self.run() }
    }
  }

  private func run() async {
    while !active.isEmpty {
      let current = active.filter { !$0.row.cancelled }
      let accepted: [Int]
      do {
        let result = try await target.perform { [head, turbo] context in
          try await head.perform { draft in
            guard let model = draft.model as? Qwen35MTPDraftModel else {
              throw ValidationError("Use a Qwen3.5 prediction head for native MTP.")
            }
            let counts = try Self.advance(current, target: context.model, head: model)
            return (counts, Self.packCommittedRows(current, precision: turbo))
          }
        }
        accepted = result.0
        peakPackedRows = max(peakPackedRows, result.1)
      } catch {
        log.error("batch.prediction_failed error=\(String(describing: error), privacy: .private)")
        for entry in current { entry.row.abortGeneration() }
        accepted = []
      }
      peakVerificationRows = max(peakVerificationRows, accepted.count)
      active.removeAll { $0.row.finished || $0.row.cancelled }
      await afterStep(accepted)
    }
    running = false
  }

  // Rejection rolls back the proposal and may replay the anchor. Only pack the committed prefix.
  private static func packCommittedRows(_ entries: [Entry], precision: TurboKVPrecision?) -> Int {
    guard let precision else { return 0 }
    var packed = 0
    for entry in entries where !entry.row.finished && !entry.row.cancelled {
      let row = entry.row
      if row.target.contains(where: { layer in
        type(of: layer) == KVCacheSimple.self && layer.offset > TurboKVPrecision.compressionStart
      }) {
        _ = maybeTurboQuantizeKVCache(
          cache: &row.target,
          keyBits: precision.keyBits,
          valueBits: precision.valueBits,
          quantizedKVStart: TurboKVPrecision.compressionStart,
          mseEightBitKeys: precision.keyBits == UInt8.bitWidth)
        for case let layer as TurboQuantKVCache in row.target { layer.compressRawCache() }
      }
      if row.target.contains(where: { ($0 as? TurboQuantKVCache)?.isCompressed == true }) {
        packed += 1
      }
    }
    return packed
  }

  private static func prefill(
    _ joining: [Entry], target: any LanguageModel, head: Qwen35MTPDraftModel
  ) throws {
    if !joining.isEmpty {
      let inputs = joining.map(\.prompt)
      let (logits, hidden) = try forward(target, joining, inputs)
      for (index, entry) in joining.enumerated() {
        let count = inputs[index].count
        let row = entry.row
        _ = row.verify(logits: logits[index..<(index + 1), (count - 1)..<count, 0...])
        entry.prompt.removeAll()
        if row.finished || row.cancelled { continue }
        let prompt = MLXArray(inputs[index], [1, count])
        let features = hidden[index..<(index + 1), 0..<count, 0...]
        let bonus = MLXArray([Int32(row.anchor)])
        if let boundary = entry.boundaryHidden {
          entry.boundaryHidden = nil
          let resumed = head.resumeDrafterState(
            target: target,
            suffixTokens: prompt,
            suffixTargetHidden: features,
            targetBoundaryHidden: boundary,
            firstBonus: bonus,
            positionDeltas: nil,
            state: &entry.prediction,
            sampler: row.draftSampler)
          precondition(resumed, "The restored MTP prefix must align with the verified suffix.")
        } else {
          head.prepareDrafterState(
            target: target,
            promptTokens: prompt,
            targetHidden: features,
            firstBonus: bonus,
            positionDeltas: nil,
            state: &entry.prediction,
            sampler: row.draftSampler)
        }
      }
    }
  }

  private static func advance(
    _ entries: [Entry], target: any LanguageModel, head: Qwen35MTPDraftModel
  ) throws -> [Int] {
    let joining = entries.filter { !$0.prompt.isEmpty }
    let ready = entries.filter(\.prompt.isEmpty)
    try prefill(joining, target: target, head: head)
    guard !ready.isEmpty else { return [] }
    let inputs = ready.map { entry -> [Int] in
      let row = entry.row
      if row.canPropose, let token = entry.prediction.seedToken {
        row.proposals.append(token.item(Int.self))
      }
      for case let recurrent as MambaCache in row.target { recurrent.checkpoint() }
      return [row.anchor] + row.proposals
    }
    let (logits, hidden) = try forward(target, ready, inputs)
    var replay = [Entry]()
    var anchors = [[Int]]()
    var counts = [Int]()
    for (index, entry) in ready.enumerated() {
      let row = entry.row
      let accepted = row.verify(logits: logits[index..<(index + 1)])
      counts.append(accepted)
      if row.finished || row.cancelled { continue }
      if accepted == 0, inputs[index].count > 1, row.target.contains(where: { $0 is MambaCache }) {
        // Rejection restores the recurrent checkpoint before the anchor. Remove the
        // anchor from attention too, then recompute it for just the affected rows.
        for layer in row.target where !(layer is MambaCache) { _ = layer.trim(1) }
        replay.append(entry)
        anchors.append([inputs[index][0]])
      } else {
        for case let recurrent as MambaCache in row.target { _ = recurrent.trim(0) }
      }
      head.commitDrafterState(
        target: target,
        targetHidden: hidden[index..<(index + 1)],
        draftTokens: MLXArray(Array(inputs[index].dropFirst()), [1, inputs[index].count - 1]),
        acceptedCount: accepted,
        finalToken: MLXArray([Int32(row.anchor)]),
        positionDeltas: nil,
        state: &entry.prediction,
        sampler: row.draftSampler)
    }
    if !replay.isEmpty { _ = try forward(target, replay, anchors) }
    return counts
  }

  private static func forward(
    _ target: any LanguageModel, _ entries: [Entry], _ inputs: [[Int]]
  ) throws -> (MLXArray, MLXArray) {
    let reader = (target as? Qwen35Model)?.expertStreaming
    try reader?.throwIfFailed()
    let lengths = inputs.map(\.count)
    guard let width = lengths.max() else {
      throw ValidationError("Provide tokens for the MTP batch.")
    }
    let ids = inputs.flatMap { row in
      row.map(Int32.init) + [Int32](repeating: 0, count: width - row.count)
    }
    var recurrent = [RecurrentBatchLayer]()
    let layers: [KVCache] = try entries[0].row.target.indices.map { index in
      let rows = entries.map { $0.row.target[index] }
      if rows.first is MambaCache {
        guard let histories = rows as? [MambaCache] else {
          throw ValidationError("Use the same recurrent cache layout for every MTP row.")
        }
        let combined = RecurrentBatchLayer(rows: histories, lengths: lengths)
        recurrent.append(combined)
        return combined.cache
      }
      return BatchLayer(rows: rows, lengths: lengths)
    }
    var state = LMOutput.State()
    state[mtpEmitFlagKey] = true
    let output = target(
      LMInput.Text(tokens: MLXArray(ids, [entries.count, width])), cache: layers, state: state)
    guard let hidden = output.state?[mtpLastHiddenStatesKey] else {
      throw ValidationError("The Qwen MTP target did not return hidden states.")
    }
    let indices = inputs.indices.map { MLXArray([Int32($0)]) }
    let saved = recurrent.flatMap { $0.commit(indices: indices) }
    eval([hidden, output.logits] + saved)
    try reader?.throwIfFailed()
    return (output.logits, hidden)
  }
}
