//
//  ChatMemoryEstimate+DeepSeek.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM

extension ChatMemoryEstimate {
  struct DeepSeekV4: IndexedText {
    private let config: DeepseekV4Configuration
    let bytes: Int64
    let uncertain: Bool
    var limit: Int { config.maxPositionEmbeddings }
    var vocabulary: Int { config.vocabulary }
    private let indexed: Int64 = 4
    private let tileRows: Int64 = 32

    init(_ metadata: Data) throws {
      do {
        config = try JSONDecoder().decode(DeepseekV4Configuration.self, from: metadata)
        try config.validateModelConfiguration()
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let model = try decoder.decode(Model.self, from: metadata)
        uncertain = model.unknownPrecision
        bytes = try uncertain ? Limits.floatBytes : model.elementBytes()
      } catch {
        throw EstimationError.invalid("Check the DeepSeek V4 Flash configuration. \(error)")
      }
    }

    private func allocation(rows: Int64, width: Int64) throws -> Int64 {
      let payload = try product(rows, width, bytes)
      return try sum(payload, allocatorPadding([payload], pageSize: Int64(getpagesize())))
    }

    private func pool(tokens: Int64, ratio: Int64, width: Int64) throws -> Int64 {
      let completed = try allocation(rows: tokens / ratio, width: width)
      let lanes = ratio == indexed ? Limits.pair : 1
      let pending = try allocation(rows: min(tokens, ratio - 1), width: product(width, lanes))
      let overlap = ratio == indexed && tokens >= ratio
      let previous = try overlap ? allocation(rows: ratio, width: width) : 0
      // Each partial group retains its projections and gates. A complete group stores one row.
      return try sum(completed, product(Limits.pair, sum(pending, previous)))
    }

    func cacheBytes(_ tokens: Int64, step _: Int64) throws -> Int64 {
      // All attention heads share one local tensor for both keys and values.
      let width = Int64(config.headDim)
      let local = try allocation(rows: min(tokens, Int64(config.window)), width: width)
      var total = try product(Int64(config.layers), local)
      for value in config.ratios.prefix(config.layers) where value > 0 {
        let ratio = Int64(value)
        total = try sum(total, pool(tokens: tokens, ratio: ratio, width: width))
        if ratio == indexed {
          total = try sum(total, pool(tokens: tokens, ratio: ratio, width: Int64(config.indexDim)))
        }
      }
      return total
    }

    func workspace(tokens: Int64, rows: Int64) throws -> Int64 {
      let residual = try normalization(rows: rows)
      let experts = try feedForward(rows: rows)
      let logits = try product(rows, Int64(config.vocabulary), Limits.floatBytes)
      var peak = max(experts, logits)
      for ratio in Set(config.ratios.prefix(config.layers)) {
        let work = try attention(tokens: tokens, rows: rows, ratio: Int64(ratio))
        peak = max(peak, work)
      }
      return try sum(residual, peak)
    }

    private func normalization(rows: Int64) throws -> Int64 {
      // The residual mix normalizes all streams in FP32 and balances a square coefficient matrix.
      let streams = Int64(config.streams)
      let width = try product(streams, Int64(config.hiddenSize))
      let streamBuffers: Int64 = 4
      let state = try product(rows, width, sum(bytes, product(streamBuffers, Limits.floatBytes)))
      let coefficients = try product(streams, sum(streams, Limits.pair))
      let scaleSteps = try product(Limits.pair, Int64(config.iterations))
      let balance = try product(scaleSteps, streams, sum(streams, 1))
      let mixes = try product(rows, sum(coefficients, balance), Limits.floatBytes)
      let cast = try product(width, coefficients, Limits.floatBytes)
      return try sum(state, mixes, cast)
    }

    private func feedForward(rows: Int64) throws -> Int64 {
      let scoreBuffers: Int64 = 4
      let scores = try product(rows, Int64(config.experts), scoreBuffers, Limits.floatBytes)
      let routes = try product(rows, Int64(config.topK))
      let choices = try product(routes, Limits.pair, Limits.floatBytes)
      // Both routed and shared experts allocate gate, up and product activations.
      let projections: Int64 = 3
      let count = try sum(routes, product(rows, Int64(config.shared)))
      let inner = try product(count, Int64(config.intermediate), projections, bytes)
      let reordered = try product(routes, Int64(config.hiddenSize), projections, bytes)
      let weighted = try product(count, Int64(config.hiddenSize), Limits.floatBytes)
      return try sum(scores, choices, inner, reordered, weighted)
    }

    private func attention(tokens: Int64, rows: Int64, ratio: Int64) throws -> Int64 {
      let width = Int64(config.headDim)
      let heads = Int64(config.heads)
      let queries = try product(rows, heads, width, bytes)
      let projections: Int64 = 3
      let output = try product(Int64(config.groups), Int64(config.outputRank))
      let rank = try sum(Int64(config.queryRank), output)
      let projected = try product(rows, rank, bytes)
      let window = Int64(config.window)
      let joined = try product(min(tokens, sum(window, rows)), width, bytes)
      let tile = min(rows, tileRows)
      let recent = min(tokens, try sum(window, tile - 1))
      let pooled = ratio > 0 ? tokens / ratio : 0
      let sparse = ratio == indexed && pooled > config.indexTopK
      let selected = sparse ? Int64(config.indexTopK) : pooled
      let columns = try sum(recent, selected)
      let scores = try product(tile, heads, sum(columns, 1), projections, Limits.floatBytes)
      let mask = try product(tile, sum(columns, pooled), Int64(MemoryLayout<Bool>.stride))
      let gathered = try product(sparse ? tile : 1, columns, width, bytes)
      let selection = try sparse ? indexWorkspace(tile: tile, pooled: pooled) : 0
      let pooling = try compressor(tokens: tokens, rows: rows, ratio: ratio)
      let core = try sum(projected, joined, product(projections, queries))
      return try sum(core, pooling, selection, scores, mask, gathered)
    }

    private func compressor(tokens: Int64, rows: Int64, ratio: Int64) throws -> Int64 {
      guard ratio > 0 else { return 0 }
      let lanes = ratio == indexed ? Limits.pair : 1
      let width = try sum(Int64(config.headDim), ratio == indexed ? Int64(config.indexDim) : 0)
      let pending = min(tokens, try sum(rows, ratio - 1))
      let projected = try product(pending, lanes, width, bytes, Limits.pair)
      let groups = pending / ratio
      // Pooling applies the gate bias, softmax and weighted sum in FP32.
      let buffers: Int64 = 4
      let normalized = try product(groups, ratio, lanes, width, buffers, Limits.floatBytes)
      return try sum(projected, normalized)
    }

    private func indexWorkspace(tile: Int64, pooled: Int64) throws -> Int64 {
      let heads = Int64(config.indexHeads)
      let width = Int64(config.indexDim)
      // DeepseekV4Attention limits the score tile to this many elements or one query.
      let budget: Int64 = 8_388_608
      let row = try product(heads, pooled)
      let elements = try min(product(tile, row), max(row, budget))
      let scoreBuffers: Int64 = 3
      let scores = try product(elements, scoreBuffers, Limits.floatBytes)
      let cast = try product(pooled, width, Limits.floatBytes)
      let queries = try product(tile, heads, width, Limits.floatBytes)
      let ranked = try product(tile, pooled, scoreBuffers, Limits.floatBytes)
      let gathered = try product(tile, Int64(config.indexTopK), Int64(config.headDim), bytes)
      return try sum(scores, cast, queries, ranked, gathered)
    }
  }
}
