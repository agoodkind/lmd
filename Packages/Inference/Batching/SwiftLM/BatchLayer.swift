//
//  BatchLayer.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "BatchLayer")

/// Each row owns its unpadded history. A model call sees one padded batch.
final class BatchLayer: BaseKVCache, KVCacheAttentionProtocol {
  private static let tokenAxis = 2
  let rows: [KVCache]
  let lengths: [Int]
  let offsets: [Int]
  let keyCount: Int

  init(rows: [KVCache], lengths: [Int]) {
    self.rows = rows
    self.lengths = lengths
    self.offsets = rows.map(\.offset)
    self.keyCount = zip(offsets, lengths).map(+).max() ?? 0
    super.init()
  }

  override var ropeOffset: RoPEOffset {
    .batch(MLXArray(offsets.map(Int32.init)))
  }

  override func makeMask(
    n count: Int, windowSize _: Int?, returnArray _: Bool
  ) -> MLXFast.ScaledDotProductAttentionMaskMode {
    let positions = MLXArray.arange(count, dtype: .int32).reshaped(1, 1, count, 1)
    let keys = MLXArray.arange(keyCount, dtype: .int32)
    let starts = MLXArray(offsets.map(Int32.init)).reshaped(rows.count, 1, 1, 1)
    let sizes = MLXArray(lengths.map(Int32.init)).reshaped(rows.count, 1, 1, 1)
    let visible = (keys .<= starts + positions) & (keys .< starts + sizes)
    if Device.defaultDevice().deviceType == .cpu {
      // MLXLMCommon's CPU attention adds the mask directly to the scores.
      return .array(MLX.where(visible, MLXArray(Float.zero), MLXArray(-Float.infinity)))
    }
    return .array(visible)
  }

  override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
    if let stored = rows.first as? StoredAttentionCache, stored.format == .int8 {
      let layers = rows.compactMap { $0 as? StoredAttentionCache }
      precondition(layers.count == rows.count, "All INT8 rows must use stored attention.")
      return updateSignedBatch(layers, keys: keys, values: values)
    }
    var batchKeys: [MLXArray] = []
    var batchValues: [MLXArray] = []
    for index in rows.indices {
      let row = index..<(index + 1)
      let valid = 0..<lengths[index]
      let (key, value) = updateRow(
        rows[index],
        keys: keys[row, 0..., valid, 0...],
        values: values[row, 0..., valid, 0...])
      let extra = keyCount - key.dim(Self.tokenAxis)
      let widths: [IntOrPair] = [0, 0, [0, extra], 0]
      batchKeys.append(extra == 0 ? key : padded(key, widths: widths))
      batchValues.append(extra == 0 ? value : padded(value, widths: widths))
    }
    return (concatenated(batchKeys), concatenated(batchValues))
  }

  /// Append only the valid tokens, then decode the combined planes once.
  private func updateSignedBatch(
    _ layers: [StoredAttentionCache],
    keys: MLXArray,
    values: MLXArray
  ) -> (MLXArray, MLXArray) {
    let format = AttentionCacheFormat.int8
    precondition(layers.count == lengths.count && layers.allSatisfy { $0.format == format })
    let histories = layers.indices.map { index -> [MLXArray] in
      let row = index..<(index + 1)
      let valid = 0..<lengths[index]
      let cache = layers[index]
      cache.appendPacked(
        format.encode(keys: keys[row, 0..., valid, 0...], values: values[row, 0..., valid, 0...]))
      let extra = keyCount - cache.offset
      guard extra > 0 else { return cache.state }
      let widths: [IntOrPair] = [0, 0, [0, extra], 0]
      return cache.state.map { padded($0, widths: widths) }
    }
    let planes = (0..<format.arrayCount).map { plane in
      concatenated(histories.map { $0[plane] })
    }
    return format.decode(planes, dtype: keys.dtype)
  }

  private func updateRow(_ cache: KVCache, keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray)
  {
    guard let stored = cache as? StoredAttentionCache, stored.format == .bf16 else {
      return cache.update(keys: keys, values: values)
    }
    stored.appendPacked([keys.asType(.bfloat16), values.asType(.bfloat16)])
    let history = stored.state
    return (history[0], history[1])
  }

  func updateAndAttend(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
  ) -> MLXArray {
    if rows.contains(where: { $0 is QuantizedKVCache || $0 is TurboQuantKVCache }) {
      // Each quantizer owns its group geometry and its history. Only pad the attention outputs.
      let output = rows.indices.map { index -> MLXArray in
        let row = index..<(index + 1)
        let length = lengths[index]
        let valid = 0..<length
        let cache = rows[index]
        let attended = attentionWithCacheUpdate(
          queries: queries[row, 0..., valid, 0...],
          keys: keys[row, 0..., valid, 0...],
          values: values[row, 0..., valid, 0...],
          cache: cache,
          scale: scale,
          mask: cache.makeMask(n: length, windowSize: nil, returnArray: false))
        let extra = queries.dim(Self.tokenAxis) - length
        return extra == 0 ? attended : padded(attended, widths: [0, 0, [0, extra], 0])
      }
      return concatenated(output)
    }
    let (cachedKeys, cachedValues) = update(keys: keys, values: values)
    if let stored = rows.first as? StoredAttentionCache, stored.format == .bf16 {
      // Pack the history in BF16 before converting to the query precision.
      return MLXFast.scaledDotProductAttention(
        queries: queries,
        keys: cachedKeys.asType(queries.dtype),
        values: cachedValues.asType(queries.dtype),
        scale: scale,
        mask: mask)
    }
    return MLXFast.scaledDotProductAttention(
      queries: queries,
      keys: cachedKeys,
      values: cachedValues,
      scale: scale,
      mask: mask)
  }
}
