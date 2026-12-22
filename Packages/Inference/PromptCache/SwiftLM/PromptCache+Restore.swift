//
//  PromptCache+Restore.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDServing
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "PromptCacheRestore")

extension PromptCache {
  struct RestoredPrefix {
    let source: CachedState
    let length: Int

    var features: MLXArray? {
      guard let head = source.features else { return nil }
      if length > source.tokens.count, let tail = source.reply?.features {
        return concatenated([head, tail], axis: 1)
      }
      return head[0..., ..<length, 0...]
    }
  }

  func restore(
    newTokens: [Int],
    into cache: [KVCache],
    scope: PromptCacheScope? = nil,
    prefill: PrefillState? = nil
  ) -> Int? {
    restoreSnapshot(newTokens: newTokens, into: cache, scope: scope, prefill: prefill)?.count
  }

  func restoreSnapshot(
    newTokens: [Int],
    into cache: [KVCache],
    scope: PromptCacheScope?,
    prefill: PrefillState? = nil,
    countMiss: Bool = true
  ) -> (count: Int, visionDelta: Int?)? {
    let request = Lookup(
      tokens: newTokens, cache: cache, scope: scope, prefill: prefill, limit: nil)
    return restore(request, countMiss: countMiss).map { ($0.length, $0.source.visionDelta) }
  }

  func restoreHybrid(
    newTokens: [Int],
    limit: Int,
    into cache: [KVCache],
    scope: PromptCacheScope?,
    prefill: PrefillState?
  ) -> RestoredPrefix? {
    let request = Lookup(
      tokens: newTokens, cache: cache, scope: scope, prefill: prefill, limit: limit)
    return restore(request, countMiss: true)
  }

  private struct Lookup {
    let tokens: [Int]
    let cache: [KVCache]
    let scope: PromptCacheScope?
    let prefill: PrefillState?
    // Only hybrid lookups specify a boundary for the recurrent state.
    let limit: Int?

    var supportsTrimming: Bool {
      cache.allSatisfy { layer in
        !layer.recurrentPromptState
          && (layer is KVCacheSimple || layer is RotatingKVCache
            || CompressedPromptLayer(layer) != nil)
      }
    }

    func sharedPrefix(_ entry: CachedState) -> Int {
      let maximum = limit ?? tokens.count
      let shared = min(PromptCache.commonPrefixLength(entry.tokens, tokens), maximum)
      guard shared == entry.tokens.count, let reply = entry.reply else { return shared }
      return min(maximum, reply.match(tokens, promptCount: shared))
    }

    func apply(_ entry: CachedState, point: ResumePoint) -> RestoredPrefix {
      let count = min(point.length, entry.tokens.count)
      entry.restoreLayers(into: cache, length: count)
      if let checkpoint = point.checkpoint {
        for (index, state) in checkpoint.layers {
          var layer = cache[index]
          layer.state = state.map(detachedArray)
        }
      }
      if point.length > count, let reply = entry.reply {
        // If the tail fails validation, the prompt alone is still reusable.
        guard reply.append(to: cache, count: point.length - count) else {
          return RestoredPrefix(source: entry, length: count)
        }
        prefill?.replayedReply = true
      }
      return RestoredPrefix(source: entry, length: point.length)
    }
  }

  private struct ResumePoint {
    let length: Int
    let checkpoint: RecurrentCheckpoint?
  }

  private func restore(_ request: Lookup, countMiss: Bool) -> RestoredPrefix? {
    var search = PromptCacheSearch()
    var fromDisk = false
    var restored = 0
    defer {
      request.prefill?.reuse = search.result(
        restored: restored,
        fromDisk: fromDisk,
        replay: request.limit == nil && restored == request.tokens.count)
    }
    if let scope = request.scope, scope.generation != generation { return nil }
    request.prefill?.replayedReply = replyFingerprints.contains { fingerprint in
      fingerprint.matches(request.tokens, scope: request.scope?.digest)
    }
    if request.limit == nil, !request.supportsTrimming {
      misses += 1
      return nil
    }

    var best: (index: Int, point: ResumePoint)?
    for (index, entry) in entries.enumerated()
    where entry.digest == request.scope?.digest && entry.compatible(with: request.cache) {
      let shared = request.sharedPrefix(entry)
      search.match(shared, lost: entry.lostPositions)
      if let point = resumePoint(entry, request: request, shared: shared),
        point.length > (best?.point.length ?? 0)
      {
        best = (index, point)
      }
    }
    if let diskHit = diskMatch(request, exceeding: best?.point.length ?? 0, search: &search) {
      best = diskHit
      fromDisk = true
    }
    guard let best else {
      if countMiss { misses += 1 }
      return nil
    }
    let entry = entries.remove(at: best.index)
    entries.insert(entry, at: 0)
    enforceLimit()
    let result = request.apply(entry, point: best.point)
    restored = result.length
    hits += 1
    if restored == best.point.length {
      reportCacheHit(
        result,
        newTokens: request.tokens,
        hybrid: request.limit != nil,
        checkpoint: best.point.checkpoint)
    }
    log.debug(
      "cache.restored count=\(restored, privacy: .public) disk=\(fromDisk, privacy: .public)")
    return result
  }

  private func resumePoint(_ entry: CachedState, request: Lookup, shared: Int) -> ResumePoint? {
    if request.limit != nil {
      return hybridResumePoint(entry, cache: request.cache, shared: shared).map { point in
        ResumePoint(length: point.length, checkpoint: point.checkpoint)
      }
    }
    return usableMatch(
      entry, newTokens: request.tokens, cache: request.cache, shared: shared
    ).map { ResumePoint(length: $0, checkpoint: nil) }
  }

  private func diskMatch(
    _ request: Lookup, exceeding threshold: Int, search: inout PromptCacheSearch
  ) -> (index: Int, point: ResumePoint)? {
    let lookup = PromptCacheDisk.Lookup(
      tokens: request.tokens,
      digest: request.scope?.digest,
      exceeding: threshold,
      limit: request.limit)
    guard
      let found = disk?.best(
        lookup,
        cache: request.cache,
        search: &search,
        score: { entry, shared in
          resumePoint(entry, request: request, shared: shared)?.length
        }), let point = resumePoint(found.state, request: request, shared: found.shared)
    else { return nil }
    var candidate = found.state
    diskHits += 1
    if maxEntries > 1 { candidate.shareBlocks(with: entries, cache: request.cache) }
    entries.append(candidate)
    return (entries.count - 1, point)
  }
}
