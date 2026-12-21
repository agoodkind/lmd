//
//  DFlashReply.swift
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

private let log = AppLogger.logger(category: "DFlashReply")

/// The DFlash scheduler owns the tensors. The HTTP consumer only signals cancellation
/// and waits for the scheduler to publish its final checkpoint.
final class DFlashReply: DFlashReplyRecorder, @unchecked Sendable {
  private static let featureRank = 3
  private static let indexedLayers = 2
  let pageSize = ReplyCheckpoint.pageSize
  private let store: PromptCache
  private let scope: PromptCacheScope
  private let prompt: [Int]
  private let boundary: Int
  private let prefill: PrefillState

  private let lock = NSLock()
  private var cancel: (@Sendable () -> Void)?
  private var complete = false
  private var waiters: [CheckedContinuation<Void, Never>] = []

  private var position: Int
  private var pending: [MLXArray] = []
  private var pages: [MLXArray] = []
  private var checkpoint: RecurrentCheckpoint?

  init(
    store: PromptCache,
    scope: PromptCacheScope,
    prompt: [Int],
    boundary: Int,
    prefill: PrefillState
  ) {
    self.store = store
    self.scope = scope
    self.prompt = prompt
    self.boundary = boundary
    self.position = boundary
    self.prefill = prefill
  }

  func bindCancel(_ cancel: @escaping @Sendable () -> Void) {
    lock.withLock { self.cancel = cancel }
  }

  func cancelAndWait() async {
    await withCheckedContinuation { continuation in
      let stop = lock.withLock { () -> (@Sendable () -> Void)? in
        guard !complete, let cancel else { return nil }
        waiters.append(continuation)
        return cancel
      }
      if let stop { stop() } else { continuation.resume() }
    }
  }

  func record(cache: [KVCache], features: MLXArray, start: Int) {
    guard position == start, features.ndim == Self.featureRank, features.dim(0) == 1 else { return }
    position += features.dim(1)
    let end = position - position % pageSize
    guard end > start, end > prompt.count else {
      pending.append(features)
      return
    }

    // A proposal can cross the boundary before the target rejects a later token.
    guard let state = snapshot(cache, at: end) else {
      pending.append(features)
      return
    }
    let cut = end - start
    pending.append(features[0..., ..<cut, 0...])
    let page = concatenated(pending, axis: 1)
    // Release references to the other rows and rejected positions in this batch.
    pages.append(MLXArray(data: page.asData(access: .noCopyIfContiguous)))
    pending.removeAll(keepingCapacity: true)
    if end < position { pending.append(features[0..., cut..., 0...]) }
    checkpoint = state
  }

  private func snapshot(_ cache: [KVCache], at end: Int) -> RecurrentCheckpoint? {
    var saved: [Int: [MLXArray]] = [:]
    var index = 0
    for layer in cache {
      if let state = layer as? Qwen4RecurrentCache {
        if state.isArmed {
          guard let values = state.verificationState(at: end) else { return nil }
          saved[index] = values
        } else {
          guard state.offset == end else { return nil }
          saved[index] = state.state.map(detachedArray)
        }
        index += 1
      } else if layer is CacheList {
        index += Self.indexedLayers
      } else {
        return nil
      }
    }
    guard !saved.isEmpty else { return nil }
    eval(saved.values.flatMap(\.self))
    return RecurrentCheckpoint(position: end, layers: saved)
  }

  func finish(cache: [KVCache], generated: [Int]) async {
    defer {
      let completedWaiters = lock.withLock {
        complete = true
        cancel = nil
        defer { waiters.removeAll() }
        return waiters
      }
      for waiter in completedWaiters { waiter.resume() }
    }
    guard let checkpoint, let layout = Qwen4PromptState(cache),
      let snapshot = RecurrentReply(
        layers: layout.layers, promptCount: prompt.count, last: checkpoint),
      checkpoint.position <= prompt.count + generated.count
    else { return }
    let suffix = concatenated(pages, axis: 1)
    eval(suffix)
    await store.saveRecurrentReply(
      prompt: prompt,
      boundary: boundary,
      generated: generated,
      snapshot: snapshot,
      scope: scope,
      prefill: prefill,
      features: suffix)
  }
}
