//
//  Qwen4Attention+Cache.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLX
import MLXLMCommon

extension Qwen4DeltaNet {
  func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: ArraysCache?) -> MLXArray {
    let next = forward(
      x,
      mask: mask,
      lengths: cache?.currentLengths,
      previous: (cache?[0], cache?[1]),
      update: gatedDeltaUpdate
    )
    cache?[0] = next.history
    cache?[1] = next.state
    cache?.advance(x.dim(1))
    cache?.offset += x.dim(1)
    return cache?.committingDelta(next.output) ?? next.output
  }
}

// MARK: - Qwen4Attention

extension Qwen4Attention {
  func callAsFunction(
    _ x: MLXArray,
    cache: CacheList?,
    rotary: Qwen4Rotary?,
    rows: [CacheList]? = nil
  ) -> MLXArray {
    attend(
      x,
      context: Context(cache: cache, rotary: rotary, rows: rows),
      offset: { $0?[0].offset ?? 0 },
      update: { cache, keys, values in
        cache?[1].update(keys: keys, values: values) ?? (keys, values)
      },
      apply: Self.applyAttention
    )
  }

  private static func applyAttention(_ cache: CacheList?, projection: Projection) -> MLXArray {
    // DFlash trims both child caches using the parent offset after verification.
    defer { cache?.offset = projection.total }
    if let packed = cache?[0] as? any StoredAttentionLayer,
      let rows = projection.rows(total: projection.total)
    {
      return packed.updateAndAttend(
        queries: projection.queries,
        keys: projection.keys,
        values: projection.values,
        scale: projection.scale,
        rows: rows
      )
    }
    if projection.canSelectRows, let plain = cache?[0] as? KVCacheSimple,
      type(of: plain) == KVCacheSimple.self, !plain.turboQuantEnabled
    {
      let (keys, values) = plain.update(keys: projection.keys, values: projection.values)
      let sequenceAxis = 2
      let rows = projection.rows(total: keys.dim(sequenceAxis))
      precondition(rows != nil, "Qwen4 row selection requires indexer scores.")
      return projection.decode(keys: keys, values: values, rows: rows.unsafelyUnwrapped)
    }
    let mask =
      projection.mask.map { MLXFast.ScaledDotProductAttentionMaskMode.array($0) }
      ?? createAttentionMask(h: projection.input, cache: cache?[0])
    return attentionWithCacheUpdate(
      queries: projection.queries,
      keys: projection.keys,
      values: projection.values,
      cache: cache?[0],
      scale: projection.scale,
      mask: mask
    )
  }
}
