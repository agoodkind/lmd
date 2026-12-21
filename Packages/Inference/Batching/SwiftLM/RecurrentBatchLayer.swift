//
//  RecurrentBatchLayer.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "RecurrentBatchLayer")

/// Keep a convolution history and a gated delta matrix for each row.
struct RecurrentBatchLayer {
  private static let stateSlots = 2
  let cache = MambaCache()
  private let rows: [MambaCache]

  static func supports(_ model: any LanguageModel) -> Bool {
    model is Qwen35TextModel || model is Qwen35Model || model is Qwen3NextModel
  }

  static func accepts(_ cache: [KVCache], parameters: GenerateParameters) -> Bool {
    guard parameters.kvBits == nil, parameters.kvScheme == nil, parameters.kvCache == nil,
      parameters.attentionFormat != .nvfp4
    else { return false }
    let recurrent = cache.compactMap { $0 as? MambaCache }
    guard recurrent.allSatisfy({ $0.recurrentState == parameters.recurrentState }) else {
      return false
    }
    return !recurrent.isEmpty && recurrent.count < cache.count
      && cache.allSatisfy { layer in
        if type(of: layer) == MambaCache.self { return true }
        if let format = parameters.attentionFormat {
          return (layer as? StoredAttentionCache)?.format == format
        }
        return type(of: layer) == KVCacheSimple.self || type(of: layer) == RotatingKVCache.self
      }
  }

  init(rows: [MambaCache], lengths: [Int]) {
    self.rows = rows
    let precision = rows[0].recurrentState
    precondition(rows.allSatisfy { $0.recurrentState == precision })
    // Configure storage even for cold rows. The first forward also commits the matrix.
    if precision == .bf16 { cache.setRecurrentState(precision) }
    if lengths.contains(where: { $0 != lengths[0] }) {
      cache.prepare(lengths: lengths)
    }
    // A request joining during decode starts with zero state. Stack each slot once
    // even when the first several rows have yet to process their first prompt.
    guard let warm = rows.first(where: { $0[0] != nil }) else { return }
    let examples = (0..<Self.stateSlots).compactMap { warm[$0] }
    precondition(examples.count == Self.stateSlots, "Incomplete gated delta state.")
    for (slot, example) in examples.enumerated() {
      let zero = MLXArray.zeros(example.shape, dtype: example.dtype)
      cache[slot] = concatenated(rows.map { $0[slot] ?? zero })
    }
  }

  func commit(indices: [MLXArray]) -> [MLXArray] {
    cache.finalize()
    var saved = [MLXArray]()
    let states = (0..<Self.stateSlots).compactMap { cache[$0] }
    precondition(states.count == Self.stateSlots, "Missing gated delta state after a batch step.")
    for (slot, state) in states.enumerated() {
      for (row, index) in zip(rows, indices) {
        // A paused row must not retain the entire batch through a slice.
        let value = take(state, index, axis: 0)
        row[slot] = value
        saved.append(value)
      }
    }
    return saved
  }
}

// MARK: - RecurrentBatchPrompt

/// A recurrent row can resume only where the cache saved both state slots.
final class RecurrentBatchPrompt {
  private let boundary: Int
  private var plan: PromptCache.CheckpointPlan?
  let reply: RecurrentReply?

  init(boundary: Int, plan: PromptCache.CheckpointPlan?, reply: RecurrentReply?) {
    self.boundary = boundary
    self.plan = plan
    self.reply = reply
  }

  func nextStop(after position: Int, through end: Int) -> Int {
    guard let plan, position < boundary else { return end }
    return min(end, plan.cuts.first { $0 > position } ?? boundary)
  }

  func record(
    position: Int, prompt: [Int], cache: [KVCache], scope: PromptCacheScope?, store: PromptCache
  ) async {
    guard let current = plan else { return }
    if let cut = current.selected.firstIndex(where: { $0.position == position }) {
      plan?.selected[cut] = RecurrentCheckpoint(
        position: position, layers: recurrentSnapshot(cache))
    }
    if position == boundary {
      plan = nil
      await store.save(
        tokens: Array(prompt.prefix(boundary)),
        cache: cache,
        allowRecurrent: true,
        checkpoints: current.selected,
        discardedCheckpoints: current.discarded,
        scope: scope)
    }
  }

  func finish(
    prompt: [Int],
    generated: [Int],
    scope: PromptCacheScope?,
    prefill: PrefillState,
    store: PromptCache
  ) async {
    guard let reply, let scope else { return }
    await store.saveRecurrentReply(
      prompt: prompt,
      boundary: boundary,
      generated: generated,
      snapshot: reply,
      scope: scope,
      prefill: prefill)
  }
}
