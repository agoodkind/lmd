//
//  ContinuousBatcher+Step.swift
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

private let log = AppLogger.logger(category: "ContinuousBatcherStep")

extension ContinuousBatcher {
  static func advance(
    _ pending: [Row],
    context: ModelContext,
    cacheStore: PromptCache,
    width: Int,
    turbo: TurboKVPrecision?
  ) async -> (Set<UUID>, Int) {
    var rows = [Row]()
    var completed: Set<UUID> = []
    for row in pending {
      if row.isCancelled {
        completed.insert(row.id)
        await row.finish(model: context.model, store: cacheStore)
      } else {
        rows.append(row)
      }
    }
    guard !rows.isEmpty else { return (completed, 0) }
    let inputs = rows.map { $0.nextInput(stepSize: width) }
    let logits = Self.evaluate(
      model: context.model,
      inputs: inputs,
      caches: rows.map(\.cache),
      states: rows.map(\.visionState))
    if rows[0].storage != nil, !rows[0].validStorage() {
      for row in rows {
        completed.insert(row.id)
        row.output.finish()
      }
      return (completed, rows.count)
    }
    for row in rows where !row.isCancelled {
      guard let recurrent = row.recurrent else { continue }
      if row.prefillEnd == nil {
        await recurrent.record(
          position: row.promptIndex,
          prompt: row.prompt,
          cache: row.snapshotLayers,
          scope: row.scope,
          store: cacheStore)
      } else {
        recurrent.reply?.observe(generated: row.generated)
      }
    }
    // A partial prefill advances only this row's cache. Its sampler starts on the last prompt token.
    let ready = rows.indices.filter { index in
      let row = rows[index]
      return !row.isCancelled && row.promptIndex == row.prompt.count
    }
    guard !ready.isEmpty else {
      eval(rows.flatMap(\.cache))
      for row in rows where !row.isCancelled {
        row.progress?(row.promptIndex, row.prompt.count)
      }
      return (completed, rows.count)
    }
    await decode(
      rows,
      choices: (ready, logits),
      turbo: turbo,
      environment: (cacheStore, context.model),
      completed: &completed)
    return (completed, rows.count)
  }

  private static func decode(
    _ rows: [Row],
    choices: ([Int], [MLXArray]),
    turbo: TurboKVPrecision?,
    environment: (PromptCache, any LanguageModel),
    completed: inout Set<UUID>
  ) async {
    let (ready, logits) = choices
    let (cacheStore, model) = environment
    if let turbo {
      // Realize the cache after prefill and on the first decode step over the threshold.
      for index in ready {
        let row = rows[index]
        guard let first = row.cache.first, type(of: first) == KVCacheSimple.self,
          first.offset > TurboKVPrecision.compressionStart
        else { continue }
        turbo.prepare(&row.cache)
      }
    }
    let draws = ready.map { rows[$0].sampler.sample(logits: logits[$0]) }
    let tokens = concatenated(draws).asArray(Int.self)
    for row in rows where row.prefillEnd == nil && !row.isCancelled {
      row.progress?(row.promptIndex, row.prompt.count)
    }
    for (index, token) in zip(ready, tokens) {
      let row = rows[index]
      if row.isCancelled { continue }
      if row.prefillEnd == nil {
        row.prefillEnd = Date()
        if row.recurrent == nil {
          await cacheStore.save(tokens: row.prompt, cache: row.cache, scope: row.scope)
        }
      }
      if !row.accept(token) {
        completed.insert(row.id)
        await row.finish(model: model, store: cacheStore)
      }
    }
  }

  private static func evaluateIndexed(
    _ indexed: Qwen4MoEModel, inputs: [[Int]], caches: [[KVCache]]
  ) -> [MLXArray] {
    // Every Qwen4 row advances its own indexer by the exact number of valid tokens.
    var result = [Int: MLXArray]()
    for (length, group) in Dictionary(grouping: inputs.indices, by: { inputs[$0].count }) {
      let ids = MLXArray(group.flatMap { inputs[$0].map(Int32.init) }, [group.count, length])
      let (output, _) = indexed.forwardBatchWithCapture(
        ids, caches: group.map { caches[$0] }, captureLayerIDs: [])
      for (row, index) in group.enumerated() {
        result[index] = output[row..<(row + 1), -1, 0...]
      }
    }
    let ordered = inputs.indices.compactMap { result[$0] }
    precondition(ordered.count == inputs.count, "Every Qwen4 row must have a result.")
    return ordered
  }

  /// The library's Qwen4 indexer cache tracks one position for all rows in a batch.
  private static func evaluateSeparately(
    _ model: Qwen4MoE, inputs: [[Int]], caches: [[KVCache]]
  ) -> [MLXArray] {
    zip(inputs, caches).map { ids, cache in
      let text = LMInput.Text(tokens: MLXArray(ids.map(Int32.init), [1, ids.count]))
      return model.nextTokenLogits(text, cache: cache, state: nil).logits[0..., -1, 0...]
    }
  }

  /// Each sampler expects a single row with shape [1, vocabularySize].
  static func evaluate(
    model: LanguageModel, inputs: [[Int]], caches: [[KVCache]], states: [LMOutput.State?] = []
  ) -> [MLXArray] {
    let lengths = inputs.map(\.count)
    guard let width = lengths.max(), let first = caches.first else { return [] }
    if let indexed = model.streamedVisionDecoder ?? (model as? Qwen4MoEModel) {
      return evaluateIndexed(indexed, inputs: inputs, caches: caches)
    }
    if let qwen = model as? Qwen4MoE {
      return evaluateSeparately(qwen, inputs: inputs, caches: caches)
    }
    let vision = model as? any BatchedVisionDecoder
    var recurrent = [RecurrentBatchLayer]()
    let layers: [KVCache] =
      inputs.count == 1
      ? first
      : first.indices.map { layer in
        if first[layer] is MambaCache {
          let rows = caches.compactMap { $0[layer] as? MambaCache }
          precondition(rows.count == caches.count, "Inconsistent recurrent layers.")
          let combined = RecurrentBatchLayer(rows: rows, lengths: lengths)
          recurrent.append(combined)
          return combined.cache
        }
        let combined = BatchLayer(rows: caches.map { $0[layer] }, lengths: lengths)
        if vision != nil {
          // Qwen3-VL checks for a warm cache before it reads the per-row rotary offsets.
          combined.offset = combined.offsets.min() ?? 0
        }
        return combined
      }
    let ids = inputs.flatMap { row in
      row.map(Int32.init) + [Int32](repeating: 0, count: width - row.count)
    }
    let tokens = MLXArray(ids, [inputs.count, width])
    let logits: MLXArray
    if let vision {
      precondition(width == 1 && states.count == inputs.count)
      logits =
        vision.nextTokenLogits(
          .init(tokens: tokens), cache: layers, state: vision.batchState(states)
        ).logits
    } else {
      let output = model(tokens, cache: layers)
      if recurrent.isEmpty {
        logits = output
      } else {
        let indices = inputs.indices.map { MLXArray([Int32($0)]) }
        let committed = recurrent.flatMap { $0.commit(indices: indices) }
        logits = MLX.depends(input: output, dependencies: committed)
      }
    }
    return inputs.indices.map { index in
      logits[index..<(index + 1), lengths[index] - 1, 0...]
    }
  }
}
