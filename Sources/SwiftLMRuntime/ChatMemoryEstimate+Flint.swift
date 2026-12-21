//
//  ChatMemoryEstimate+Flint.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import SwiftLMCore

extension ChatMemoryEstimate {
  static func flintTarget(_ data: Data) throws -> FlintConfiguration {
    do {
      let config = try JSONDecoder().decode(FlintConfiguration.self, from: data)
      try config.validateModelConfiguration()
      return config
    } catch {
      throw ChatMemoryEstimate.EstimationError.invalid("Check the Flint target metadata. \(error)")
    }
  }

}

// MARK: - ChatMemoryEstimate.Model

extension ChatMemoryEstimate.Model {
  func validateFlintDraftOptions(_ options: ChatLoadOptions) throws {
    guard options.speculation == .dflash2, !options.usesVisionDFlash,
      (options.parallel ?? 1) == 1, !options.preemption, !options.streamExperts,
      options.cluster == nil, options.adapter == nil,
      options.prefillBackend == nil || options.prefillBackend == .mlx
    else {
      throw ChatMemoryEstimate.EstimationError.invalid(
        "Use Flint DFlash2 with one MLX text slot and without adapters or preemption.")
    }
  }

  func flintCosts(tokens: Int64, step: Int64, draft: Self, bits: Int) throws
    -> ChatMemoryEstimate.Costs
  {
    typealias Estimate = ChatMemoryEstimate
    typealias Limits = Estimate.Limits
    guard let types = layerTypes, let window = slidingWindow,
      let block = draft.blockSize, let captures = draft.dflashConfig?.targetLayerIds.count
    else { throw Estimate.EstimationError.invalid("Check the Flint verification window.") }
    let chunk = min(step, tokens)
    let bytes = try elementBytes()
    let pair = try keyValuePair(bytes: bytes, bits: bits)
    let full = Int64(types.count { $0 == "full_attention" })
    let local = numHiddenLayers - full
    // A rotating append can expose the previous window, the rewind reserve and a full chunk.
    let capacity = try Estimate.sum(window, block - 1)
    // A single decode can append a whole page after a nonaligned prompt.
    let paged = try min(capacity, Estimate.sum(tokens, Limits.cacheStep - 1))
    let localRows = try max(paged, min(tokens, Estimate.sum(capacity, chunk - 1)))
    let fullRows = try Estimate.cacheRows(tokens, bits: bits)
    let rows = try Estimate.sum(
      Estimate.product(full, fullRows), Estimate.product(local, localRows))
    let cache = try Estimate.product(rows, pair)
    let features = try Estimate.product(Int64(captures), hiddenSize, bytes)
    let capture = try Estimate.product(tokens, features)
    let head =
      try bytes < Limits.floatBytes && quantization == nil
      ? Estimate.product(vocabSize, hiddenSize, Limits.floatBytes) : 0
    let prompt = try flintWorkspace(rows: chunk, tokens: tokens, bytes: bytes)
    let verify = try flintWorkspace(rows: block, tokens: tokens, bytes: bytes)
    let history = try Estimate.product(local, min(tokens, window), pair)
    // The verification graph keeps each one-token ring view until MLX evaluates its block.
    let overlap = try Estimate.product(history, block)
    let verification = try Estimate.product(block, features, Limits.pair)
    return try Estimate.Costs(
      cache: cache,
      prefill: Estimate.sum(cache, head, prompt, Estimate.product(chunk, features)),
      decode: Estimate.sum(cache, head, verify, overlap, verification),
      capture: capture)
  }

  private func flintWorkspace(rows: Int64, tokens: Int64, bytes: Int64) throws -> Int64 {
    typealias Estimate = ChatMemoryEstimate
    typealias Limits = Estimate.Limits
    guard let selected = numExpertsPerTok, let experts = numExperts,
      let width = moeIntermediateSize, let shared = sharedExpertIntermediateSize,
      let dense = intermediateSize
    else { throw Estimate.EstimationError.invalid("Check the Flint expert dimensions.") }
    let projections: Int64 = 3
    let routes = try Estimate.sum(
      Estimate.product(projections, experts), Estimate.product(selected, hiddenSize))
    let routed = try Estimate.product(routes, Limits.floatBytes)
    let inner = try max(dense, Estimate.sum(shared, Estimate.product(selected, width)))
    let mlp = try Estimate.sum(routed, Estimate.product(projections, inner, bytes))
    let heads = try Estimate.sum(numAttentionHeads, Estimate.product(Limits.pair, self.heads))
    let projected = try Estimate.product(heads, dimension, bytes)
    let scores = try Estimate.unfusedAttention(self, tokens: tokens, step: rows)
    let hidden = try Estimate.product(rows, hiddenSize, bytes)
    let logits = try Estimate.product(rows, vocabSize, Limits.floatBytes)
    let attention = try Estimate.sum(scores, Estimate.product(rows, projected))
    return try Estimate.sum(hidden, max(logits, attention, Estimate.product(rows, mlp)))
  }
}
