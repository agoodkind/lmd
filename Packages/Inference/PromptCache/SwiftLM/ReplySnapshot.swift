//
//  ReplySnapshot.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import LMDServing
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "ReplySnapshot")

/// Only the HTTP finalizer reads the arrays after it joins the generation worker.
struct ReplySnapshot: @unchecked Sendable {
  let cache: [KVCache]

  func save(
    prompt: [Int],
    generated: [Int],
    to store: PromptCache,
    scope: PromptCacheScope,
    prefill: PrefillState
  ) async {
    guard let offset = cache.first?.offset, offset >= prompt.count,
      cache.allSatisfy({ layer in
        let values = layer.state
        return layer.offset == offset
          && PromptCache.validReply(layer: layer, state: values, length: offset)
      })
    else { return }
    await store.save(tokens: prompt, cache: cache, scope: scope)
    await store.saveReply(
      prompt: prompt, generated: generated, cache: cache, scope: scope, prefill: prefill)
  }
}

// MARK: - RecurrentReply

/// The generation worker alone captures state. The HTTP finalizer reads the last
/// checkpoint only after waiting for the worker to exit.
final class RecurrentReply: @unchecked Sendable {
  let layers: [KVCache]
  let promptCount: Int
  private(set) var last: RecurrentCheckpoint?

  init?(layers: [KVCache], promptCount: Int, last: RecurrentCheckpoint? = nil) {
    guard layers.contains(where: \.recurrentPromptState),
      PromptCache.supportsReply(layers.filter { !$0.recurrentPromptState }, allowStored: true)
    else { return nil }
    self.layers = layers
    self.promptCount = promptCount
    self.last = last
  }

  func observe(generated: Int) {
    let end = promptCount + generated
    guard end.isMultiple(of: ReplyCheckpoint.pageSize),
      layers.allSatisfy({ $0.recurrentPromptState || $0.offset == end })
    else { return }
    // Appending to the indexer copies its keys while a snapshot shares them. The finalizer
    // reads the indexer after the reply instead.
    let states = recurrentSnapshot(layers).filter { layers[$0.key].needsCheckpoint }
    last = RecurrentCheckpoint(position: end, layers: states)
  }
}

// MARK: - PromptCache

extension PromptCache {
  nonisolated static func replyBoundary(promptCount: Int, generatedCount: Int) -> Int? {
    guard promptCount > 0, generatedCount > 0, generatedCount <= Int.max - promptCount else {
      return nil
    }
    let total = promptCount + generatedCount
    let end = total - total % ReplyCheckpoint.pageSize
    return end > promptCount ? end : nil
  }

  nonisolated static func validReply(layer: KVCache, state: [MLXArray], length: Int) -> Bool {
    if let stored = layer as? StoredAttentionCache {
      return stored.acceptsPrompt(state, metadata: layer.metaState, length: length)
    }
    let keyValueCount = 2
    let rank = 4
    let tokenAxis = 2
    return state.count == keyValueCount
      && state.allSatisfy { layer in
        layer.ndim == rank && layer.dim(0) == 1 && layer.dim(tokenAxis) == length
      }
  }

  nonisolated static func supportsReply(_ cache: [KVCache], allowStored: Bool = false) -> Bool {
    !cache.isEmpty
      && cache.allSatisfy { layer in
        (allowStored && layer is StoredAttentionCache)
          || (type(of: layer) == KVCacheSimple.self
            && (layer as? KVCacheSimple)?.turboQuantEnabled == false)
      }
  }
}
