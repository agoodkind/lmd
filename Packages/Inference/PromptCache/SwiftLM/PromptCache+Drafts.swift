//
//  PromptCache+Drafts.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDServing
import MLXLMCommon

private let log = AppLogger.logger(category: "PromptCacheDrafts")

extension PromptCache {
  var hasNativeMTP: Bool { disk?.storesNativeMTP == true }

  func restoreNativeMTP(
    tokens: [Int],
    target: [KVCache],
    layout: NativeMTPPrompt.Layout,
    scope: PromptCacheScope,
    prefill: PrefillState
  ) -> NativeMTPPromptState? {
    guard let disk, disk.storesNativeMTP, scope.generation == generation,
      !tokens.isEmpty, target.allSatisfy({ $0.offset == 0 })
    else { return nil }
    var search = PromptCacheSearch()
    let match = disk.best(
      .init(tokens: tokens, digest: scope.digest, exceeding: tokens.count - 1),
      cache: target,
      search: &search
    ) { candidate, _ in
      guard candidate.tokens == tokens, let snapshot = candidate.nativeMTP,
        layout.accepts(target: candidate.states, state: snapshot, length: tokens.count)
      else { return nil }
      return tokens.count
    }
    guard let match, let snapshot = match.state.nativeMTP else {
      misses += 1
      prefill.reuse = search.result(restored: 0, fromDisk: false)
      return nil
    }
    for (var layer, state) in zip(target, match.state.states) { layer.state = state }
    hits += 1
    diskHits += 1
    prefill.reuse = search.result(restored: tokens.count, fromDisk: true)
    return snapshot
  }

  func saveNativeMTP(
    tokens: [Int],
    target: [KVCache],
    state: NativeMTPPromptState,
    layout: NativeMTPPrompt.Layout,
    scope: PromptCacheScope
  ) {
    guard let disk, disk.storesNativeMTP, scope.generation == generation,
      target.allSatisfy({ $0.offset == tokens.count })
    else { return }
    let states = target.map(\.state)
    guard layout.accepts(target: states, state: state, length: tokens.count) else { return }
    var snapshot = CachedState(
      tokens: tokens, states: states, metaStates: target.map(\.metaState), digest: scope.digest)
    snapshot.nativeMTP = state
    disk.save(snapshot, cache: target)
  }

  var hasStandardDraft: Bool { disk?.storesStandardDraft == true }

  func restoreStandardDraft(
    tokens: [Int], pair: StandardDraftPromptLayers, scope: PromptCacheScope, prefill: PrefillState
  ) -> Bool {
    guard let disk, disk.storesStandardDraft, disk.attentionFormat == pair.attentionFormat,
      scope.generation == generation,
      !tokens.isEmpty, pair.isAt(0)
    else { return false }
    var search = PromptCacheSearch()
    let layers = pair.all
    let match = disk.best(
      .init(tokens: tokens, digest: scope.digest, exceeding: tokens.count - 1),
      cache: layers,
      search: &search
    ) { candidate, _ in
      guard candidate.tokens == tokens, pair.accepts(candidate.states, length: tokens.count)
      else { return nil }
      return tokens.count
    }
    guard let match else {
      misses += 1
      prefill.reuse = search.result(restored: 0, fromDisk: false)
      return false
    }
    // The request owns these arrays. The server does not retain a second copy in RAM.
    for (index, var layer) in layers.enumerated() {
      layer.state = match.state.states[index]
      if layer is QuantizedKVCache { layer.metaState = match.state.metaStates[index] }
    }
    hits += 1
    diskHits += 1
    prefill.reuse = search.result(restored: tokens.count, fromDisk: true)
    return true
  }

  func saveStandardDraft(tokens: [Int], pair: StandardDraftPromptLayers, scope: PromptCacheScope) {
    guard let disk, disk.storesStandardDraft, disk.attentionFormat == pair.attentionFormat,
      scope.generation == generation,
      !tokens.isEmpty, pair.isAt(tokens.count)
    else { return }
    let layers = pair.all
    let states = layers.map(\.state)
    guard pair.accepts(states, length: tokens.count) else { return }
    disk.save(
      CachedState(
        tokens: tokens, states: states, metaStates: layers.map(\.metaState), digest: scope.digest),
      cache: layers)
  }
}
