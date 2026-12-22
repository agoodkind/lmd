//
//  PromptCache+Save.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDServing
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "PromptCacheSave")

extension PromptCache {
  struct SaveDetails {
    let allowRecurrent: Bool
    let checkpoints: [RecurrentCheckpoint]
    let resumedFrom: Int
    let discarded: Set<Int>
    let visionDelta: Int?
    let features: MLXArray?
  }

  func store(
    _ snapshot: CachedState, cache: [KVCache], exactPrefixOnly: Bool, details: SaveDetails
  ) {
    var state = snapshot
    // A resumed entry can supply checkpoints even when this save replaces it.
    var combined = details.checkpoints
    if details.allowRecurrent {
      combined =
        inheritedCheckpoints(state, resumedFrom: details.resumedFrom, cache: cache) + combined
    }
    state.checkpoints = Self.mergedCheckpoints(combined, before: state.tokens.count)
    if details.allowRecurrent {
      var lost = lostCheckpoints(state, cache: cache)
      lost.formUnion(details.discarded)
      lost.formUnion(combined.map(\.position))
      lost.subtract(state.checkpoints.map(\.position))
      state.lostPositions = lost.filter { $0 > 0 && $0 < state.tokens.count }.sorted()
    }
    entries.removeAll { entry in
      entry.digest == state.digest && entry.compatible(with: cache)
        && Self.isSuperseded(entry.tokens, by: state.tokens, exactPrefixOnly: exactPrefixOnly)
    }
    state.classes = cache.map { ObjectIdentifier(type(of: $0)) }
    if let recurrent = cache.first(where: \.recurrentPromptState) as? ArraysCache {
      state.stateFormat = recurrent.recurrentState
    }
    state.visionDelta = details.visionDelta
    if let features = details.features {
      // A snapshot must outlive the other requests in the batch.
      state.features = MLXArray(data: features.asData(access: .noCopyIfContiguous))
    }
    disk?.save(state, cache: cache)
    if maxEntries > 1 { state.shareBlocks(with: entries, cache: cache) }
    entries.insert(state, at: 0)
    enforceLimit()
    log.debug("cache.saved entries=\(self.entries.count, privacy: .public)")
  }

  private func lostCheckpoints(_ state: CachedState, cache: [KVCache]) -> Set<Int> {
    var lost = Set<Int>()
    for entry in entries where entry.digest == state.digest && entry.compatible(with: cache) {
      let shared = Self.commonPrefixLength(entry.tokens, state.tokens)
      lost.formUnion(entry.lostPositions.filter { $0 <= shared })
      if entry.tokens.count <= shared { lost.insert(entry.tokens.count) }
      for checkpoint in entry.checkpoints where checkpoint.position <= shared {
        lost.insert(checkpoint.position)
      }
    }
    return lost
  }

  private func inheritedCheckpoints(
    _ state: CachedState, resumedFrom: Int, cache: [KVCache]
  ) -> [RecurrentCheckpoint] {
    guard resumedFrom > 0,
      let source = entries.first(where: { entry in
        guard entry.digest == state.digest, entry.compatible(with: cache),
          entry.states.count == cache.count
        else { return false }
        let shared = Self.commonPrefixLength(entry.tokens, state.tokens)
        if shared >= resumedFrom { return true }
        guard shared == entry.tokens.count, let reply = entry.reply,
          shared + reply.tokens.count == resumedFrom
        else { return false }
        return state.tokens.dropFirst(shared).starts(with: reply.tokens)
      })
    else { return [] }
    return inheritedCheckpoints(source: source, resumedFrom: resumedFrom, cache: cache)
  }

  func inheritedCheckpoints(
    source: CachedState, resumedFrom: Int, cache: [KVCache]
  ) -> [RecurrentCheckpoint] {
    var inherited = source.checkpoints.filter { $0.position <= resumedFrom }
    func inherit(position: Int, states: [[MLXArray]]) {
      var layers: [Int: [MLXArray]] = [:]
      for (index, layer) in cache.enumerated() where layer.recurrentPromptState {
        layers[index] = states[index]
      }
      inherited.append(RecurrentCheckpoint(position: position, layers: layers))
    }
    if source.tokens.count <= resumedFrom {
      inherit(position: source.tokens.count, states: source.states)
    }
    if source.tokens.count < resumedFrom, let reply = source.reply {
      inherit(position: resumedFrom, states: reply.layers)
    }
    return inherited
  }
}
