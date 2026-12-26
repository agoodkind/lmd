//
//  PromptCache+Replies.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels
import LMDServing
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "PromptCacheReplies")

extension PromptCache {
  private func rememberReply(scope: PromptCacheScope?, prompt: [Int], generated: [Int]) {
    let fingerprint = ReplyFingerprint(scope: scope?.digest, prompt: prompt, generated: generated)
    replyFingerprints.removeAll { $0.scope == fingerprint.scope && $0.digest == fingerprint.digest }
    replyFingerprints.insert(fingerprint, at: 0)
    if replyFingerprints.count > maxEntries { replyFingerprints.removeLast() }
  }

  private struct RecurrentLayers {
    var states: [[MLXArray]] = []
    var previous: [Int: [MLXArray]] = [:]
    var metadata: [[String]]

    init?(base: CachedState, layers: [KVCache], last: RecurrentCheckpoint) {
      metadata = base.metaStates
      for (layerIndex, layer) in layers.enumerated() {
        if layer is IndexerPromptLayer {
          previous[layerIndex] = base.states[layerIndex]
          states.append(layer.state.map { $0[0..., ..<last.position, 0...] })
        } else if layer.recurrentPromptState {
          guard let end = last.layers[layerIndex], end.count == base.states[layerIndex].count else {
            return nil
          }
          previous[layerIndex] = base.states[layerIndex]
          states.append(end)
        } else {
          guard layer.offset >= last.position else { return nil }
          let prefix = layer.state.map { $0[.ellipsis, ..<last.position, 0...] }
          if let packed = layer as? StoredAttentionCache {
            metadata[layerIndex] = packed.metadata(length: last.position)
            guard
              packed.acceptsPrompt(prefix, metadata: metadata[layerIndex], length: last.position)
            else {
              return nil
            }
          }
          states.append(prefix)
        }
      }
    }
  }

  func saveRecurrentReply(
    prompt: [Int],
    boundary: Int,
    generated: [Int],
    snapshot: RecurrentReply,
    scope: PromptCacheScope,
    prefill: PrefillState = PrefillState(),
    features: MLXArray? = nil
  ) {
    let layers = snapshot.layers
    guard scope.generation == generation, let last = snapshot.last,
      last.position > prompt.count, last.position <= prompt.count + generated.count,
      let index = entries.firstIndex(where: { entry in
        entry.digest == scope.digest && entry.tokens.count == boundary
          && prompt.starts(with: entry.tokens) && entry.compatible(with: layers)
      })
    else { return }
    let base = entries[index]
    let count = last.position - prompt.count
    let ids = Array(prompt[boundary...]) + generated.prefix(count)
    if let head = base.features {
      let widthAxis = 2
      guard let features, features.shape == [1, ids.count, head.dim(widthAxis)],
        features.dtype == head.dtype
      else { return }
    } else if features != nil {
      return
    }
    let durable = prefill.replayedReply && count >= ReplyCheckpoint.pageSize
    guard let saved = RecurrentLayers(base: base, layers: layers, last: last) else { return }
    let indices = Set(saved.previous.keys)
    rememberReply(scope: scope, prompt: prompt, generated: generated)
    entries[index].reply = ReplyCheckpoint(
      tokens: ids[...],
      states: saved.states,
      promptCount: boundary,
      durable: durable,
      recurrent: indices,
      features: features)
    guard durable, let disk else { return }
    let checkpoint = RecurrentCheckpoint(position: boundary, layers: saved.previous)
    var full = CachedState(
      tokens: base.tokens + ids,
      states: saved.states,
      metaStates: saved.metadata,
      digest: scope.digest)
    full.checkpoints = base.checkpoints + [checkpoint]
    full.lostPositions = base.lostPositions
    full.stateFormat = base.stateFormat
    if let head = base.features, let features {
      full.features = concatenated([head, features], axis: 1)
    }
    disk.save(full, cache: layers, replyStart: boundary)
  }

  func saveReply(
    prompt: [Int],
    generated: [Int],
    cache: [KVCache],
    scope: PromptCacheScope?,
    prefill: PrefillState,
    visionDelta: Int? = nil
  ) {
    if let scope, scope.generation != generation { return }
    guard Self.supportsReply(cache, allowStored: true), let available = cache.first?.offset,
      available > prompt.count, cache.allSatisfy({ $0.offset == available }),
      let end = Self.replyBoundary(
        promptCount: prompt.count,
        generatedCount: min(generated.count, available - prompt.count))
    else { return }
    let states = cache.map(\.state)
    guard
      zip(cache, states).allSatisfy({ layer, state in
        Self.validReply(layer: layer, state: state, length: available)
      })
    else { return }

    rememberReply(scope: scope, prompt: prompt, generated: generated)

    // A reply confined to the prompt's last page never warrants a disk write.
    let count = end - prompt.count
    let durable = prefill.replayedReply && count >= ReplyCheckpoint.pageSize
    let ids = generated.prefix(count)
    if let index = entries.firstIndex(where: { entry in
      entry.digest == scope?.digest && entry.visionDelta == visionDelta && entry.tokens == prompt
        && entry.compatible(with: cache)
    }) {
      entries[index].reply = ReplyCheckpoint(
        tokens: ids,
        states: states,
        promptCount: prompt.count,
        durable: durable)
    }
    guard durable, let disk else { return }
    let prefix = states.map { $0.map { $0[.ellipsis, ..<end, 0...] } }
    let metadata = cache.map { layer in
      (layer as? StoredAttentionCache)?.metadata(length: end) ?? layer.metaState
    }
    var snapshot = CachedState(
      tokens: prompt + ids,
      states: prefix,
      metaStates: metadata,
      digest: scope?.digest)
    snapshot.visionDelta = visionDelta
    disk.save(snapshot, cache: cache, replyStart: prompt.count)
  }
}
