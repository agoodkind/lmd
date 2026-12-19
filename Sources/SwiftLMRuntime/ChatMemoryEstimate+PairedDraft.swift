//
//  ChatMemoryEstimate+PairedDraft.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import SwiftLMCore

private let log = AppLogger.logger(category: "PairedDraftMemoryEstimate")

extension ChatMemoryEstimate {
  struct Reservation {
    let target: Int64
    let draft: Int64
    let prefill: Int64
    let decode: Int64

    var total: Int64 { get throws { try sum(target, draft, max(prefill, decode)) } }
  }
}

// MARK: - ChatMemoryEstimate.Model

extension ChatMemoryEstimate.Model {
  func pairedStoredCosts(
    tokens: Int64, step: Int64, options: ChatLoadOptions, isDraft: Bool
  ) throws -> ChatMemoryEstimate.Costs {
    if options.activeKVDiskMB != nil {
      return try ChatMemoryEstimate.activeDraftCosts(
        self, tokens: tokens, step: step, options: options)
    }
    var model = self
    if model.unknownPrecision { model.dtype = "float32" }
    let nativeDraft = isDraft && options.usesCompressedDraftTarget
    let cacheOptions = nativeDraft ? nil : options
    let bits = try model.cacheBits(cacheOptions, request: nil, bounded: false, gguf: nil)
    let proposals = Int64(ChatLoadOptions.pairedStoredDraftTokens)
    let promptRows = min(step, tokens)
    let draftContinuationRows: Int64 = 2
    let decodeRows = min(tokens, isDraft ? draftContinuationRows : proposals + 1)
    // The first target verification can include the remaining prompt and the proposals.
    let firstRound = promptRows + (isDraft ? 0 : min(proposals, tokens - promptRows))
    func reserve(rows: Int64) throws -> ChatMemoryEstimate.Costs {
      var costs = try model.costs(
        tokens: tokens,
        step: rows,
        bits: bits,
        bounded: false,
        dflash: nil,
        options: cacheOptions,
        promptCaching: false)
      let scores = try ChatMemoryEstimate.unfusedAttention(
        model,
        tokens: tokens,
        step: rows,
        layers: model.numHiddenLayers)
      if scores > 0 {
        let expanded = try model.packedWorkspace(
          length: rows,
          history: tokens,
          bytes: model.elementBytes(),
          bits: bits,
          format: cacheOptions?.kvFormat)
        costs.prefill = try max(costs.prefill, ChatMemoryEstimate.sum(scores, expanded))
      }
      return try costs.includingHistory(model, tokens: tokens, bits: bits, diskStep: nil)
    }
    var result = try reserve(rows: max(firstRound, decodeRows))
    result.decode = try reserve(rows: decodeRows).prefill
    if isDraft {
      // The verifier still reads the draft probability rows when it checks proposals.
      let scores = try ChatMemoryEstimate.product(
        proposals, model.vocabSize, ChatMemoryEstimate.Limits.floatBytes)
      result.prefill = try ChatMemoryEstimate.sum(result.prefill, scores)
      result.decode = try ChatMemoryEstimate.sum(result.decode, scores)
    }
    if !isDraft, options.turboKV {
      result.prefill = try ChatMemoryEstimate.sum(result.prefill, result.cache)
      result.decode = try ChatMemoryEstimate.sum(result.decode, result.cache)
    }
    if (options.parallel ?? 1) > 1 {
      try model.reservePairedBatch(&result, tokens: tokens)
    }
    // SwiftLM restores paired prefixes into request-owned caches.
    result.snapshots = nil
    result.retainsDraftWorkspace = !isDraft
    log.debug("memory.paired_cache_estimated cache_bytes=\(result.cache, privacy: .public)")
    return result
  }

  private func reservePairedBatch(_ result: inout ChatMemoryEstimate.Costs, tokens: Int64) throws {
    let rows = try ChatMemoryEstimate.product(tokens, numHiddenLayers, heads)
    let expanded = try ChatMemoryEstimate.product(
      rows, dimension, ChatMemoryEstimate.Limits.pair, ChatMemoryEstimate.Limits.floatBytes)
    let packing = try ChatMemoryEstimate.sum(result.cache, result.cache, expanded)
    result.prefill = try ChatMemoryEstimate.sum(result.prefill, packing)
    result.decode = try ChatMemoryEstimate.sum(result.decode, packing)
  }
}
