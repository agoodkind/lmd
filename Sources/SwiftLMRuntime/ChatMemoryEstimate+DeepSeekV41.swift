//
//  ChatMemoryEstimate+DeepSeekV41.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels

private let log = AppLogger.logger(category: "DeepSeekV41Memory")

extension ChatMemoryEstimate {
  struct DeepSeekV41: IndexedText {
    private let config: DeepseekV41Configuration.Text
    let bytes: Int64
    let uncertain: Bool
    var limit: Int { config.maxPositionEmbeddings }
    var vocabulary: Int { config.vocabulary }
    private let intBytes = Int64(MemoryLayout<Int>.stride)
    private let indexBytes = Int64(MemoryLayout<Int32>.stride)

    init(_ metadata: Data, floatWeights: Bool) throws {
      do {
        let model = try JSONDecoder().decode(DeepseekV41Configuration.self, from: metadata)
        try model.validateModelConfiguration()
        config = model.text
        let precision = try indexedPrecision(metadata, floatWeights: floatWeights)
        bytes = precision.bytes
        uncertain = precision.uncertain
      } catch {
        throw EstimationError.invalid("Check the DeepSeek V4.1 Flash configuration. \(error)")
      }
    }

    func cacheBytes(_ tokens: Int64, step _: Int64) throws -> Int64 {
      let width = Int64(config.headDim)
      let local = try allocation(rows: min(tokens, Int64(config.window)), width: width)
      var total = try product(Int64(config.layers), local)
      // A KV source owns the compressed values and index keys. Later indexers reuse both.
      for layer in config.kvSources {
        let ratio = Int64(config.ratios[layer])
        let count = tokens / ratio
        let values = try allocation(rows: count, width: width)
        let keys = try allocation(rows: count, width: Int64(config.indexDim))
        let pending = try product(ratio - 1, Limits.pair, width, Limits.floatBytes)
        total = try sum(total, values, keys, pending)
      }
      if !config.engramLayers.isEmpty {
        // One token history serves all Engram layers in a request.
        total = try sum(total, product(Int64(config.ngramSize - 1), intBytes))
      }
      return total
    }

    private func allocation(rows: Int64, width: Int64) throws -> Int64 {
      let size = try product(rows, width, bytes)
      return try sum(size, allocatorPadding([size], pageSize: Int64(getpagesize())))
    }

    func workspace(tokens: Int64, rows: Int64) throws -> Int64 {
      // Earlier tiles can have more query rows than the final tile at long contexts.
      let maxRows: Int64 = 32
      let tile = min(maxRows, rows)
      let hidden = try product(rows, Int64(config.hiddenSize), bytes)
      let logits = try product(rows, Int64(config.vocabulary), Limits.floatBytes)
      let residual = try streamBytes(tile)
      let experts = try expertBytes(tile)
      let engram = try engramBytes(tile)
      let attention = try attentionBytes(tokens: tokens, tile: tile)
      return try sum(hidden, max(logits, sum(residual, max(engram, attention, experts))))
    }

    private func streamBytes(_ rows: Int64) throws -> Int64 {
      let streams = Int64(config.streams)
      let width = try product(streams, Int64(config.hiddenSize))
      let buffers: Int64 = 4
      let state = try product(rows, width, sum(bytes, product(buffers, Limits.floatBytes)))
      let coefficients = try product(streams, sum(streams, Limits.pair))
      let iterations = try product(Limits.pair, Int64(config.iterations))
      let balance = try product(iterations, streams, sum(streams, 1))
      let mix = try product(rows, sum(coefficients, balance), Limits.floatBytes)
      return try sum(state, mix, product(width, coefficients, Limits.floatBytes))
    }

    private func expertBytes(_ rows: Int64) throws -> Int64 {
      let routes = try product(rows, Int64(config.topK))
      let scoreBuffers: Int64 = 4
      let scores = try product(rows, Int64(config.experts), scoreBuffers, Limits.floatBytes)
      let ids = try product(routes, sum(indexBytes, Limits.floatBytes))
      let projections: Int64 = 3
      let active = try sum(routes, product(rows, Int64(config.shared)))
      let inner = try product(active, projections, Int64(config.intermediate), bytes)
      let grouped = try product(routes, projections, Int64(config.hiddenSize), bytes)
      let weighted = try product(active, Int64(config.hiddenSize), Limits.floatBytes)
      return try sum(scores, ids, inner, grouped, weighted)
    }

    private func engramBytes(_ rows: Int64) throws -> Int64 {
      guard !config.engramLayers.isEmpty else { return 0 }
      let orders = Int64(config.ngramSize - 1)
      let streams = Int64(config.streams)
      let count = try product(rows, orders, Int64(config.engramHeads))
      let hashes = try product(count, Int64(config.engramLayers.count), Limits.pair, indexBytes)
      let lookup = try product(count, Int64(config.engramDim), bytes)
      let latent = try product(rows, sum(streams, 1), Int64(config.hiddenSize), Limits.floatBytes)
      // Query normalization, key normalization and their gated product use FP32.
      let buffers: Int64 = 3
      let mix = try product(rows, streams, Int64(config.hiddenSize), buffers, Limits.floatBytes)
      return try sum(hashes, lookup, latent, mix)
    }

    private func attentionBytes(tokens: Int64, tile: Int64) throws -> Int64 {
      let width = Int64(config.headDim)
      let heads = Int64(config.heads)
      let groups = try product(Int64(config.groups), Int64(config.outputRank))
      let rank = try sum(Int64(config.queryRank), groups)
      let residual = try product(tile, rank, bytes)
      let query = try product(tile, heads, width, sum(bytes, Limits.floatBytes))
      let local = min(tokens, try sum(Int64(config.window), tile))
      let ratio = config.kvSources.map { config.ratios[$0] }.min()
      let pooled = ratio.map { tokens / Int64($0) } ?? 0
      let selected = min(pooled, Int64(config.indexTopK))
      let columns = try sum(local, selected)
      let inputs = try product(sum(local, pooled), width, Limits.floatBytes)
      let gathered = try product(tile, sum(columns, selected), width, Limits.floatBytes)
      let matrices: Int64 = 3
      let scores = try product(tile, heads, sum(columns, 1), matrices, Limits.floatBytes)
      let mask = try product(tile, columns, Int64(MemoryLayout<Bool>.stride))
      let index = try indexWorkspace(tokens: tokens, pooled: pooled, tile: tile)
      let projections = try product(tile, width, Limits.floatBytes, matrices)
      return try sum(residual, query, inputs, gathered, scores, mask, index, projections)
    }

    private func indexWorkspace(tokens: Int64, pooled: Int64, tile: Int64) throws -> Int64 {
      guard pooled > 0 else { return 0 }
      let heads = Int64(config.indexHeads)
      let width = Int64(config.indexDim)
      let budget: Int64 = 8_388_608
      let bound = try max(budget, product(tokens, heads))
      let elements = try min(bound, product(heads, pooled, tile))
      let matrices: Int64 = 3
      let dot = try product(elements, matrices, Limits.floatBytes)
      let normalized = try product(tile, heads, width, Limits.floatBytes)
      let keys = try product(pooled, width, Limits.floatBytes)
      let rows = try product(tile, pooled)
      let ranked = try product(rows, sum(product(Limits.pair, Limits.floatBytes), indexBytes))
      let selected = try product(tile, min(Int64(config.indexTopK), pooled), indexBytes)
      var result = try sum(dot, normalized, keys, ranked, selected)
      if config.candidateSource >= 0 {
        let block = Int64(config.blockSize)
        let count = try sum(pooled, block - 1) / block
        let maxima = try product(tile, count, sum(block, matrices), Limits.floatBytes)
        let candidates = try product(tile, min(count, Int64(config.blockCount)), block, indexBytes)
        result = try sum(result, maxima, candidates)
      }
      return result
    }
  }

  static func deepSeekStorage(_ directory: URL, v41Metadata: Data?) throws
    -> (sizes: [Int64], floatWeights: Bool)
  {
    let model = try v41Metadata.map { metadata in
      try JSONDecoder().decode(DeepseekV41Configuration.self, from: metadata)
    }
    try model?.validateModelConfiguration()
    var sizes: [Int64] = []
    var stacked: [String: Int64] = [:]
    let excluded =
      model == nil
      ? ["mtp", "model.mtp"]
      : ["vision", "aligner", "image_start", "image_newline", "image_end", "mtp"]
    var wide = false
    func normalized(_ name: String) -> String {
      guard model != nil else { return name }
      if name.hasPrefix("media.") { return String(name.dropFirst("media.".count)) }
      guard name.hasPrefix("language_model.") else { return name }
      return String(name.dropFirst("language_model.".count))
    }
    func included(_ name: String) -> Bool {
      if model != nil, name.hasSuffix(".ffn.gate.bias_vl") { return false }
      let path = normalized(name)
      return !excluded.contains { path == $0 || path.hasPrefix($0 + ".") }
    }
    func observe(name: String, dtype: String?) {
      guard dtype == "F32", included(name), !hyperConnectionParameter(name),
        !name.contains(".ffn.gate."), !name.hasSuffix(".attn_sink"),
        !name.hasSuffix(".compressor.ape"), !name.hasSuffix(".engram.q_weight"),
        !name.hasSuffix(".engram.k_weight")
      else { return }
      wide = true
    }
    let expert = #/layers\.([0-9]+)\.ffn\.experts\.[0-9]+\.(w[123])\.(weight|scales|biases)/#
    for (name, size) in try safetensorSizes(in: directory, observe: observe) where included(name) {
      // The loader combines the experts into one tensor per layer, projection and field.
      if model != nil, let match = normalized(name).wholeMatch(of: expert) {
        let key = "\(match.1).\(match.2).\(match.3)"
        stacked[key] = try sum(stacked[key] ?? 0, size)
      } else {
        sizes.append(size)
      }
    }
    sizes += stacked.values
    guard !sizes.isEmpty else {
      throw EstimationError.invalid("Provide the converted DeepSeek text weight shards.")
    }
    if let model, !model.text.engramLayers.isEmpty {
      let file = directory.appendingPathComponent("engram_token_map.json")
      do {
        try model.validateEngramTokenMap(Data(contentsOf: file))
      } catch {
        throw EstimationError.invalid("Provide a valid engram_token_map.json. \(error)")
      }
      sizes.append(try product(Int64(model.text.vocabulary), Int64(MemoryLayout<Int>.stride)))
    }
    log.debug("deepseek.resident_tensors count=\(sizes.count, privacy: .public)")
    return (sizes, wide)
  }
}
