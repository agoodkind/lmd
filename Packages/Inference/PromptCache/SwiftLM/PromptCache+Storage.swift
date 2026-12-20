//
//  PromptCache+Storage.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDServing
import MLX

private let log = AppLogger.logger(category: "PromptCacheStorage")

extension PromptCache {
  func scope(for salt: PromptCacheSalt?) -> PromptCacheScope {
    PromptCacheScope(digest: salt?.digest, generation: generation)
  }

  func report(clear: Bool = false) throws -> PromptCacheReport {
    if clear {
      // A clear invalidates saves from requests that started earlier.
      generation &+= 1
      entries.removeAll()
      replyFingerprints.removeAll()
      try disk?.clear()
    }
    let storage = try disk?.usage()
    var usage = StorageUsage()
    for entry in entries { usage.count(entry) }
    return PromptCacheReport(
      enabled: maxEntries > 0,
      entries: entries.count,
      maxEntries: maxEntries,
      hits: hits,
      misses: misses,
      diskHits: diskHits,
      evictions: evictions,
      sharedBlocks: usage.shared.count,
      sharedBytes: usage.saved,
      retainedTensorBytes: usage.retained,
      retainedFeatureBytes: usage.featureBytes,
      retainedReplyBytes: usage.replyBytes,
      retainedCheckpointBytes: usage.checkpointBytes,
      diskEntries: storage?.entries ?? 0,
      diskBytes: storage?.bytes ?? 0,
      diskLimitBytes: storage?.budget ?? 0)
  }

  func enforceLimit() {
    if entries.count > maxEntries {
      evictions += entries.count - maxEntries
      entries.removeLast(entries.count - maxEntries)
    }
  }

  private struct StorageUsage {
    private var seen = Set<ObjectIdentifier>()
    private var arrays = Set<ObjectIdentifier>()
    var shared = Set<ObjectIdentifier>()
    var saved = 0
    var retained = 0
    var featureBytes = 0
    var replyBytes = 0
    var checkpointBytes = 0

    mutating func count(_ entry: CachedState) {
      for layer in entry.states { count(layer) }
      countFeatures(entry.features)
      if let reply = entry.reply {
        let before = retained
        for layer in reply.layers { count(layer) }
        countFeatures(reply.features)
        replyBytes += retained - before
      }
      let before = retained
      for checkpoint in entry.checkpoints {
        for layer in checkpoint.layers.values { count(layer) }
      }
      checkpointBytes += retained - before
      for block in entry.blocks {
        let id = ObjectIdentifier(block)
        if seen.insert(id).inserted {
          retained += block.bytes
        } else {
          shared.insert(id)
          saved += block.bytes
        }
      }
    }

    private mutating func count(_ layer: [MLXArray]) {
      for tensor in layer where arrays.insert(ObjectIdentifier(tensor)).inserted {
        retained += tensor.nbytes
      }
    }

    private mutating func countFeatures(_ features: MLXArray?) {
      guard let features, arrays.insert(ObjectIdentifier(features)).inserted else { return }
      featureBytes += features.nbytes
      retained += features.nbytes
    }
  }
}
