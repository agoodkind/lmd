//
//  PromptCache+Prefill.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDServing
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "PromptCachePrefill")

extension PromptCache {
  struct HybridPrefix {
    let length: Int
    let inherited: [RecurrentCheckpoint]
    let lost: Set<Int>

    func checkpointPlan(tokens: [Int], imStartId: Int?, boundary: Int) -> CheckpointPlan {
      let cuts = hybridCheckpointPositions(
        promptTokens: tokens, imStartId: imStartId, start: length, boundary: boundary)
      let all = inherited + cuts.map { RecurrentCheckpoint(position: $0, layers: [:]) }
      let selected = PromptCache.mergedCheckpoints(all, before: boundary)
      let discarded = lost.union(all.map(\.position)).subtracting(selected.map(\.position))
      return CheckpointPlan(
        start: length,
        boundary: boundary,
        cuts: cuts,
        selected: selected,
        discarded: discarded)
    }
  }

  struct CheckpointPlan {
    let start: Int
    let boundary: Int
    let cuts: [Int]
    var selected: [RecurrentCheckpoint]
    let discarded: Set<Int>
  }

  // Capture the selected entry during restoration. Another request can evict or replace
  // it before this request chooses the final boundary or resumes a suspended chunk.
  func restoreForPrefill(
    newTokens: [Int],
    limit: Int,
    into cache: [KVCache],
    scope: PromptCacheScope? = nil,
    prefill: PrefillState? = nil
  ) -> HybridPrefix {
    guard
      let restored = restoreHybrid(
        newTokens: newTokens, limit: limit, into: cache, scope: scope, prefill: prefill)
    else { return HybridPrefix(length: 0, inherited: [], lost: []) }
    let inherited = inheritedCheckpoints(
      source: restored.source, resumedFrom: restored.length, cache: cache)
    let lost = Set(restored.source.lostPositions.filter { $0 <= restored.length })
    return HybridPrefix(length: restored.length, inherited: inherited, lost: lost)
  }

  func restoreTurbo(
    newTokens: [Int],
    layers: Int,
    scope: PromptCacheScope,
    prefill: PrefillState,
    precision: TurboKVPrecision = .three
  ) -> (cache: [KVCache], count: Int)? {
    guard scope.generation == generation else { return nil }
    var cache: [KVCache] = (0..<layers).map { _ in KVCacheSimple() }
    let boundaryBits = 8
    let narrowGroupSize = 32
    _ = maybeTurboQuantizeKVCache(
      cache: &cache,
      keyBits: precision.keyBits,
      valueBits: precision.valueBits,
      quantizedKVStart: -1,
      mseEightBitKeys: precision.keyBits == boundaryBits)
    // Empty boundary layers use groups of 64. Prefill resolves widths such as 96 to groups of 32.
    let boundaries = cache.indices.filter { cache[$0] is QuantizedKVCache }
    if let hit = restoreSnapshot(
      newTokens: newTokens,
      into: cache,
      scope: scope,
      prefill: prefill,
      countMiss: boundaries.isEmpty)
    {
      return (cache, hit.count)
    }
    guard !boundaries.isEmpty else { return nil }
    for index in boundaries {
      cache[index] = QuantizedKVCache(groupSize: narrowGroupSize, bits: boundaryBits)
    }
    guard let count = restore(newTokens: newTokens, into: cache, scope: scope, prefill: prefill)
    else { return nil }
    return (cache, count)
  }

  func restoreDFlash(
    tokens: [Int],
    limit: Int,
    into cache: [KVCache],
    scope: PromptCacheScope,
    prefill: PrefillState
  ) -> MLXArray? {
    restoreHybrid(newTokens: tokens, limit: limit, into: cache, scope: scope, prefill: prefill)?
      .features
  }
}

// MARK: - PromptCache.CheckpointPlan

extension PromptCache.CheckpointPlan {

  func prefillHybridSegments(
    text: LMInput.Text,
    promptTokens: [Int],
    cache: [KVCache],
    promptCache: PromptCache,
    scope: PromptCacheScope? = nil,
    slot: GenerationSlot? = nil,
    prefill: (LMInput) async throws -> Void
  ) async throws {
    var plan = self
    var from = plan.start
    // Preserve the original segment shapes even when the cache discards an intermediate state.
    for stop in plan.cuts + [plan.boundary] {
      try Task.checkCancellation()
      try await prefill(LMInput(text: sliceText(text, from: from, to: stop)))
      try Task.checkCancellation()
      if let index = plan.selected.firstIndex(where: { $0.position == stop }) {
        plan.selected[index] = RecurrentCheckpoint(position: stop, layers: recurrentSnapshot(cache))
      }
      from = stop
    }
    try slot?.checkGenerationStorage()
    await promptCache.save(
      tokens: Array(promptTokens[..<plan.boundary]),
      cache: cache,
      allowRecurrent: true,
      checkpoints: plan.selected,
      discardedCheckpoints: plan.discarded,
      scope: scope)
  }
}
