//
//  ChatMemoryEstimate+Active.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "ActiveAttentionMemory")

extension ChatMemoryEstimate.Model {
  func activeElementBytes(gguf: ChatMemoryEstimate.GGUFWorkspace?) throws -> Int64 {
    // Qwen3 norms can promote Q and K independently of V. MLX uses the widest input.
    if modelType == "qwen3" || unknownPrecision { return ChatMemoryEstimate.Limits.floatBytes }
    return try elementBytes(gguf: gguf)
  }

  var slidingAttention: Bool { slidingLayers > 0 }

  var slidingLayers: Int64 {
    guard modelType == "qwen3", useSlidingWindow == .bool(true) else { return 0 }
    if let layerTypes { return Int64(layerTypes.count { $0 == "sliding_attention" }) }
    guard slidingWindow != nil else { return 0 }
    let defaultFullLayers: Int64 = 28
    return max(0, numHiddenLayers - max(0, maxWindowLayers ?? defaultFullLayers))
  }
}

// MARK: - ChatMemoryEstimate

extension ChatMemoryEstimate {
  static func activeDraftCosts(
    _ model: Model, tokens: Int64, step: Int64, options: ChatLoadOptions
  ) throws -> Costs {
    let bytes = try model.activeElementBytes(gguf: nil)
    let bits = Int(bytes * Limits.bitsPerByte)
    let proposals = Int64(ChatLoadOptions.pairedStoredDraftTokens)
    let length = try sum(step, proposals)
    let base = try model.costs(
      tokens: tokens,
      step: length,
      bits: bits,
      bounded: false,
      dflash: nil,
      options: options,
      promptCaching: false)
    let costs = try activeCosts(model, tokens: tokens, step: length, bytes: bytes, base: base)
    // Unverified proposals can still change after a tile fills.
    let extra = min(proposals, max(0, tokens - Int64(ActiveAttentionCache.tileSize)))
    let row = try model.keyValuePair(bytes: bytes, bits: bits)
    return try Costs(
      cache: sum(costs.cache, product(extra, model.numHiddenLayers, row)),
      prefill: costs.prefill,
      decode: max(costs.decode, costs.prefill),
      retainsDraftWorkspace: true)
  }

  static func activeCosts(
    _ model: Model, tokens: Int64, step: Int64, bytes: Int64, base: Costs
  ) throws -> Costs {
    guard ["qwen2", "qwen3", "llama"].contains(model.modelType), !model.slidingAttention else {
      throw EstimationError.invalid(
        "Use active disk storage with full attention on Qwen2, Qwen3 or Llama.")
    }
    guard tokens > 0 else {
      throw EstimationError.invalid("Set a context length for active disk storage.")
    }
    let rows = min(tokens, Int64(ActiveAttentionCache.tileSize))
    let elements = try product(rows, model.heads, model.dimension)
    let pair = try product(elements, Limits.pair, bytes)
    let resident = try product(model.numHiddenLayers, pair)
    let tiles = (tokens - 1) / rows
    let offsets = try product(tiles, model.numHiddenLayers, Int64(MemoryLayout<Int64>.stride))
    // Reading a tile needs its native tensors, a staging buffer and an FP32 pair.
    let tile = try sum(
      pair, product(elements, bytes), product(elements, Limits.pair, Limits.floatBytes))
    func reduction(_ length: Int64) throws -> Int64 {
      let block = min(length, Int64(ActiveAttentionCache.queryBlockSize))
      let queries = try product(model.numAttentionHeads, length)
      // Budget the query, weighted sum, normalized blocks and concatenated output.
      let vectors: Int64 = 4
      let accumulator = try product(queries, sum(product(model.dimension, vectors), Limits.pair))
      // The reduction scales and masks logits, subtracts each row maximum and exponentiates.
      let scoreBuffers: Int64 = 5
      let scores = try product(block, model.numAttentionHeads, rows, scoreBuffers)
      // Merge the rescaled previous sum and this tile's contribution into a new sum.
      let partialBuffers: Int64 = 3
      let partial = try product(block, model.numAttentionHeads, model.dimension, partialBuffers)
      let attention = try product(sum(accumulator, scores, partial), Limits.floatBytes)
      // Metal can retain both gate and up projections until the next tile evaluation.
      let projections = try product(length, model.intermediateSize ?? 0, Limits.pair, bytes)
      return try sum(attention, projections)
    }
    log.debug("active_cache.estimated resident=\(resident, privacy: .public)")
    return try Costs(
      cache: sum(resident, offsets),
      prefill: sum(base.prefill, tile, reduction(min(tokens, step))),
      decode: sum(base.decode, tile, reduction(1)))
  }
}
