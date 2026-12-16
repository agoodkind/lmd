//
//  ChatMemoryEstimate+MiniMax.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLLM

private let log = AppLogger.logger(category: "MiniMaxMemoryEstimate")

extension ChatMemoryEstimate {
  struct MiniMaxM3: IndexedText {
    private struct Text: Decodable {
      let dtype: String?
      let torchDtype: String?
    }

    private struct Precision: Decodable {
      let dtype: String?
      let torchDtype: String?
      let textConfig: Text?

      var activation: String? {
        textConfig?.dtype ?? textConfig?.torchDtype ?? dtype ?? torchDtype
      }
    }

    private let config: MiniMaxM3Configuration
    private let sparse: Int64
    private let tile: Int64 = 64
    let bytes: Int64
    let uncertain: Bool
    var limit: Int { config.maxPositionEmbeddings }
    var vocabulary: Int { config.vocabularySize }

    static func usesWeight(_ name: String) -> Bool {
      !name.hasPrefix("vision_tower.") && !name.hasPrefix("multi_modal_projector.")
        && !name.hasPrefix("patch_merge_mlp.")
    }

    init(_ metadata: Data, floatWeights: Bool) throws {
      do {
        config = try JSONDecoder().decode(MiniMaxM3Configuration.self, from: metadata)
        try config.validateModelConfiguration()
        sparse = Int64(config.sparseLayers.count { $0 })
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let precision = try decoder.decode(Precision.self, from: metadata).activation
        uncertain = precision == nil
        switch precision {
        case "float16", "bfloat16", "half":
          bytes = floatWeights ? Limits.floatBytes : Limits.halfBytes
        case "float32", nil: bytes = Limits.floatBytes
        default: throw EstimationError.invalid("Check the MiniMax M3 activation precision.")
        }
      } catch {
        throw EstimationError.invalid("Check the MiniMax M3 text configuration. \(error)")
      }
    }

    func cacheBytes(_ tokens: Int64, step _: Int64) throws -> Int64 {
      let rows = try cacheRows(tokens, bits: Int(bytes * Limits.bitsPerByte))
      let tensor = try product(rows, Int64(config.kvHeads), Int64(config.headDim), bytes)
      let page = Int64(getpagesize())
      let padded = try sum(tensor, allocatorPadding([tensor], pageSize: page))
      let full = try product(Int64(config.hiddenLayers), Limits.pair, padded)
      guard sparse > 0 else { return full }
      // The second KVCacheSimple stores one index key per token and zero-width values.
      let keys = try product(rows, Int64(config.indexDim), bytes)
      let index = try sum(keys, allocatorPadding([keys], pageSize: page))
      let total = try sum(full, product(sparse, index))
      log.debug("minimax.cache_estimated bytes=\(total, privacy: .public)")
      return total
    }

    func workspace(tokens: Int64, rows: Int64) throws -> Int64 {
      let residual = try product(rows, Int64(config.hiddenSize), sum(bytes, Limits.floatBytes))
      let logits = try product(rows, Int64(vocabulary), Limits.floatBytes)
      let attention = try attentionBytes(tokens: tokens, rows: rows)
      let mlp = try feedForward(rows)
      return try sum(residual, max(logits, attention, mlp))
    }

    private func feedForward(_ rows: Int64) throws -> Int64 {
      let projections: Int64 = 3
      let dense =
        try config.moeLayers.contains(false)
        ? product(rows, projections, Int64(config.denseIntermediateSize), bytes) : 0
      guard config.moeLayers.contains(true) else { return dense }
      let selected = Int64(config.expertsPerToken)
      let router = try product(rows, Int64(config.numExperts), projections, Limits.floatBytes)
      let choices = try product(rows, selected, Limits.pair, Limits.floatBytes)
      // The packed expert table appends one shared route to the selected expert IDs.
      let count = try product(rows, sum(selected, 1))
      let activations = try product(count, Int64(config.intermediateSize), projections, bytes)
      let ordered = try product(count, Int64(config.hiddenSize), projections, bytes)
      let weighted = try product(rows, selected, Int64(config.hiddenSize), Limits.floatBytes)
      return try max(dense, sum(router, choices, activations, ordered, weighted))
    }

    private func attentionBytes(tokens: Int64, rows: Int64) throws -> Int64 {
      let heads = Int64(config.attentionHeads)
      let pairs = try product(Int64(config.kvHeads), Limits.pair)
      let width = Int64(config.headDim)
      let qkv = try product(rows, sum(heads, pairs), width, bytes)
      let normalized = try product(rows, heads, width, Limits.floatBytes)
      let block = Int64(config.blockSize)
      let blocks = try sum(tokens, block - 1) / block
      let indexed = sparse > 0 && blocks > config.topKBlocks
      let full = sparse < config.hiddenLayers || !indexed
      let dense = try full ? product(rows, tokens) : 0
      let count = min(rows, tile)
      // MiniMaxM3Attention caps the expanded mask at Int32.max elements per tile.
      let tileLimit = max(tokens, Int64(Int32.max) / heads)
      let cells = try indexed ? min(product(count, tokens), tileLimit) : 0
      let mask = try product(max(dense, product(cells, heads)), Int64(MemoryLayout<Bool>.stride))
      let scores: Int64
      if Limits.FusedHeadWidth(rawValue: width) == nil {
        let matrices: Int64 = 3
        scores = try product(max(dense, cells), heads, matrices, Limits.floatBytes)
      } else {
        scores = 0
      }
      let index = try indexBytes(tokens: tokens, rows: rows, cells: cells, blocks: blocks)
      return try sum(qkv, normalized, mask, scores, index)
    }

    private func indexBytes(tokens: Int64, rows: Int64, cells: Int64, blocks: Int64) throws
      -> Int64
    {
      guard sparse > 0 else { return 0 }
      let width = Int64(config.indexDim)
      let keys = try product(rows, width, bytes)
      guard cells > 0 else { return keys }
      let heads = Int64(config.indexHeads)
      let queries = try product(rows, heads, width, sum(bytes, Limits.floatBytes))
      let history = try product(tokens, width, Limits.floatBytes)
      // The indexer masks future keys before padding the final block and ranking maxima.
      let groups = try product(min(tile, rows), blocks, heads)
      let scores = try product(cells, heads, Limits.pair, Limits.floatBytes)
      let padded = try product(groups, Int64(config.blockSize), Limits.floatBytes)
      let rankingBuffers: Int64 = 3
      let ranked = try product(groups, rankingBuffers, Limits.floatBytes)
      let masks = try product(sum(groups, product(cells, heads)), Limits.pair)
      return try sum(keys, queries, history, scores, padded, ranked, masks)
    }
  }
}
