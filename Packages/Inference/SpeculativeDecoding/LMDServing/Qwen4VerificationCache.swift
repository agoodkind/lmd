//
//  Qwen4VerificationCache.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "Qwen4VerificationCache")

final class Qwen4VerificationCache: BaseKVCache, Qwen4BatchCache {
  private static let recurrentSlots = 2
  private static let recurrentSlotsWithPLE = 4
  private static let tokenHistorySlot = 3

  private let rows: [KVCache]
  private let width: Int

  init(rows: [KVCache], width: Int) {
    self.rows = rows
    self.width = width
    super.init()
  }

  var attentionRows: [CacheList] {
    let lists = rows.compactMap { $0 as? CacheList }
    precondition(
      lists.count == rows.count, "Each indexed Qwen4 layer requires a CacheList per request.")
    return lists
  }

  func withRecurrentState(
    hasPLE: Bool,
    eosTokenID: Int,
    captureRow: (Int, ArraysCache) -> Void,
    forward: (ArraysCache) -> (MLXArray, MLXArray?)
  ) -> (MLXArray, MLXArray?) {
    let caches = rows.compactMap { $0 as? ArraysCache }
    precondition(
      caches.count == rows.count, "Each recurrent Qwen4 layer requires an ArraysCache per request.")
    for (index, cache) in caches.enumerated() {
      captureRow(index, cache)
    }
    let slots = hasPLE ? Self.recurrentSlotsWithPLE : Self.recurrentSlots
    let joined = combine(caches, slots: slots, eosTokenID: eosTokenID)
    var result = forward(joined)
    for (index, cache) in caches.enumerated() {
      for slot in 0..<slots {
        if let state = joined[slot] {
          cache[slot] = state[index..<(index + 1)]
        }
      }
      cache.advance(width)
      cache.offset += width
      // Mixed batches store each BF16 row only after splitting the FP32 result.
      if joined.recurrentState != .bf16 { result.0 = cache.committingDelta(result.0) }
    }
    log.debug("verification.cache_updated rows=\(caches.count, privacy: .public)")
    return result
  }

  private func combine(_ caches: [ArraysCache], slots: Int, eosTokenID: Int) -> ArraysCache {
    let joined = ArraysCache(size: slots)
    if caches.allSatisfy({ $0.recurrentState == .bf16 }) { joined.setRecurrentState(.bf16) }
    for slot in 0..<slots {
      guard let example = caches.lazy.compactMap({ $0[slot] }).first else { continue }
      // A new sequence starts after an end token.
      let fill = slot == Self.tokenHistorySlot ? eosTokenID : 0
      joined[slot] = concatenated(
        caches.map { cache in
          cache[slot] ?? MLXArray.full(example.shape, values: MLXArray(fill), dtype: example.dtype)
        })
    }
    if caches.contains(where: { $0.currentLengths != nil }) {
      joined.prepare(lengths: concatenated(caches.map { $0.currentLengths ?? MLXArray([width]) }))
    }
    return joined
  }
}
