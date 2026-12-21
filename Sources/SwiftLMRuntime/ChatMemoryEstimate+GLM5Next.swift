//
//  ChatMemoryEstimate+GLM5Next.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels

private let log = AppLogger.logger(category: "GLM5NextMemory")

extension ChatMemoryEstimate {
  struct GLM5Next: IndexedText {
    let config: GLM5NextConfiguration.Text
    let bytes: Int64
    let uncertain: Bool

    var limit: Int { config.maxPositionEmbeddings }
    var vocabulary: Int { config.vocabulary }
    private let projections: Int64 = 3
    private let tile: Int64 = 32

    init(_ metadata: Data, floatWeights: Bool) throws {
      do {
        let model = try JSONDecoder().decode(GLM5NextConfiguration.self, from: metadata)
        try model.validateModelConfiguration()
        config = model.text
        let precision = try indexedPrecision(metadata, floatWeights: floatWeights)
        bytes = precision.bytes
        uncertain = precision.uncertain
      } catch {
        throw EstimationError.invalid("Check the GLM-5 Next text configuration. \(error)")
      }
    }

    private func allocation(_ size: Int64) throws -> Int64 {
      try sum(size, allocatorPadding([size], pageSize: Int64(getpagesize())))
    }

    func cacheBytes(_ tokens: Int64, step _: Int64) throws -> Int64 {
      let linear = config.linear
      let width = try product(Int64(linear.heads), Int64(linear.dimension))
      let history = try product(Int64(linear.kernel - 1), projections, width, bytes)
      let matrix = try product(width, Int64(linear.dimension), Limits.floatBytes)
      let recurrent = try product(
        Int64(linear.linearLayers.count), sum(allocation(history), allocation(matrix)))

      // Attention uses every latent row. Only the independent index keys use pooling.
      let group = Int64(config.poolSize)
      let key = try product(Int64(config.indexDim), bytes)
      let latent = try allocation(product(tokens, Int64(config.latentRank), bytes))
      let pooled = try allocation(product(tokens / group, key))
      let partial = try allocation(product(min(tokens, group - 1), key))
      let sparse = try product(
        Int64(linear.sparseLayers.count), sum(latent, pooled, partial, partial))
      log.debug(
        "glm.cache recurrent=\(recurrent, privacy: .public) sparse=\(sparse, privacy: .public)")
      return try sum(recurrent, sparse)
    }

    func workspace(tokens: Int64, rows: Int64) throws -> Int64 {
      let count = min(tile, rows)
      let hidden = try product(rows, Int64(config.hiddenSize), bytes)
      let vocab = try product(rows, Int64(config.vocabulary), Limits.floatBytes)
      let live = try streamMix(count)
      let work = try max(
        linearAttention(count), sparseAttention(tokens: tokens, rows: count), feedForward(count))
      return try sum(hidden, max(vocab, sum(live, work)))
    }

    private func streamMix(_ rows: Int64) throws -> Int64 {
      // Each sublayer normalizes and combines the residual streams in FP32.
      let streams = Int64(config.streams)
      let width = try product(streams, Int64(config.hiddenSize))
      let buffers: Int64 = 4
      let state = try product(rows, width, sum(bytes, product(buffers, Limits.floatBytes)))
      let coefficients = try product(streams, sum(streams, Limits.pair))
      let iterations = try product(Limits.pair, Int64(config.iterations))
      let balance = try product(iterations, streams, sum(streams, 1))
      let mix = try product(rows, sum(coefficients, balance), Limits.floatBytes)
      return try sum(state, mix)
    }

    private func linearAttention(_ rows: Int64) throws -> Int64 {
      let linear = config.linear
      let heads = Int64(linear.heads)
      let dimension = Int64(linear.dimension)
      let width = try product(heads, dimension)
      let combined = try product(width, projections)
      let convolution = try product(sum(rows, Int64(linear.kernel - 1)), combined, bytes)
      let projected = try product(rows, combined, projections, bytes)
      // Query and key normalization, decay and the output gate each use a full FP32 row.
      let normalized: Int64 = 4
      let gates = try product(rows, sum(product(normalized, width), heads), Limits.floatBytes)
      let narrow = try product(rows, Limits.pair, dimension, bytes)
      let state = try product(width, dimension, Limits.floatBytes)
      // The delta update reads the decayed matrix and computes an outer product.
      return try sum(convolution, projected, gates, narrow, state, state)
    }

    private func sparseAttention(tokens: Int64, rows: Int64) throws -> Int64 {
      let heads = Int64(config.heads)
      let rank = Int64(config.latentRank)
      let budget = Int64(config.indexTopK)
      let selecting = tokens > budget
      let width = try sum(Int64(config.keyDim), Int64(config.valueDim), product(rank, Limits.pair))
      let dimensions = try sum(Int64(config.queryRank), rank, product(heads, width))
      let projected = try product(rows, dimensions, bytes)
      let tail = Int64(config.poolSize - 1)
      let columns = try selecting ? sum(budget, tail) : tokens
      let scores = try product(rows, heads, columns, projections, Limits.floatBytes)
      let mask = try product(rows, columns, Int64(MemoryLayout<Bool>.stride))
      let gathered = try selecting ? product(rows, columns, rank, bytes) : 0
      let partial = min(tokens, try sum(rows, tail))
      let pooling = try product(partial, Int64(config.indexDim), projections, Limits.floatBytes)
      let index = try selecting ? selection(tokens: tokens, rows: rows, columns: columns) : 0
      return try sum(projected, scores, mask, gathered, pooling, index)
    }

    private func selection(tokens: Int64, rows: Int64, columns: Int64) throws -> Int64 {
      let heads = Int64(config.indexHeads)
      let groups = tokens / Int64(config.poolSize)
      let queries = try product(rows, heads, sum(Int64(config.indexDim), 1), bytes)
      let budget: Int64 = 8_388_608
      let perQuery = try product(heads, groups)
      let cells = try min(product(rows, perQuery), max(perQuery, budget))
      let dot = try product(cells, projections, Limits.floatBytes)
      let ids = Int64(MemoryLayout<Int32>.stride)
      let ranked = try product(cells / heads, sum(Limits.floatBytes, Limits.floatBytes, ids))
      let selected = try product(rows, columns, Limits.pair, ids)
      return try sum(queries, dot, ranked, selected)
    }

    private func feedForward(_ rows: Int64) throws -> Int64 {
      let hidden = Int64(config.hiddenSize)
      let denseWidth = config.denseLayers > 0 ? Int64(config.intermediate) : 0
      let dense = try product(rows, denseWidth, projections, bytes)
      let scores = try product(rows, Int64(config.experts), projections, Limits.floatBytes)
      let routes = try product(rows, Int64(config.topK))
      let choices = try product(routes, Limits.pair, Limits.floatBytes)
      let count = try sum(routes, product(rows, Int64(config.shared)))
      let inner = try product(count, projections, Int64(config.moeIntermediate), bytes)
      let grouped = try product(routes, hidden, projections, bytes)
      let weighted = try product(count, hidden, Limits.floatBytes)
      return try max(dense, sum(scores, choices, inner, grouped, weighted))
    }
  }

  static func glmStorage(
    in directory: URL,
    metadata: Data,
    validate: ((String, String?, [Int]?, Int64) throws -> Void)? = nil
  ) throws -> (sizes: [Int64], floatWeights: Bool) {
    let model = try JSONDecoder().decode(GLM5NextConfiguration.self, from: metadata)
    try model.validateModelConfiguration()
    let config = model.text
    var types: [String: String] = [:]
    let tensors = try safetensorSizes(in: directory, validate: validate) { name, dtype in
      types[name] = dtype
    }
    let excluded = [
      "visual.", "model.visual.", "vision_tower.", "vision_model.", "mtp.", "model.mtp.",
      "model.language_model.layers.\(config.layers).", "model.layers.\(config.layers).",
    ]
    let expert = #/(.+\.mlp)\.experts\.\d+\.(gate_proj|down_proj|up_proj)\.(weight|biases|scales)/#
    let convolution = #/(.+\.self_attn)\.[qkv]_conv1d\.weight/#
    var resident: [String: Int64] = [:]
    var wide = false
    for (name, payload) in tensors {
      guard !excluded.contains(where: { name.hasPrefix($0) }) else { continue }
      let dtype = types[name]
      if name.hasSuffix(".mlp.gate.weight") {
        // The router expands packed coefficients into one FP32 matrix.
        resident[name] = try product(
          Int64(config.experts), Int64(config.hiddenSize), Limits.floatBytes)
        continue
      }
      if name.hasSuffix(".mlp.gate.scales") || name.hasSuffix(".mlp.gate.biases") { continue }
      if glmFloatParameter(name) {
        resident[name] =
          try dtype == "F16" || dtype == "BF16" ? product(payload, Limits.pair) : payload
        continue
      }
      // The recurrent output gate casts its normalized result back to the activation dtype.
      wide = wide || (dtype == "F32" && !name.hasSuffix(".self_attn.o_norm.weight"))
      if let match = name.wholeMatch(of: expert) {
        let stacked = "\(match.1).switch_mlp.\(match.2).\(match.3)"
        resident[stacked] = try sum(resident[stacked] ?? 0, payload)
      } else if let match = name.wholeMatch(of: convolution) {
        let fused = "\(match.1).conv1d.weight"
        resident[fused] = try sum(resident[fused] ?? 0, payload)
      } else if name.hasSuffix(".self_attn.kv_b_proj.weight") {
        let width = try sum(Int64(config.keyDim), Int64(config.valueDim))
        guard payload.isMultiple(of: width) else {
          throw EstimationError.invalid("Check the GLM latent attention projection size.")
        }
        let query = try product(payload / width, Int64(config.keyDim))
        resident[name] = query
        resident[name + ".values"] = payload - query
      } else {
        resident[name] = payload
      }
    }
    guard !resident.isEmpty else {
      throw EstimationError.invalid("Provide converted GLM-5 Next text weights.")
    }
    return (Array(resident.values), wide)
  }

  private static func glmFloatParameter(_ name: String) -> Bool {
    name.hasSuffix(".A_log") || name.hasSuffix(".dt_bias")
      || name.hasSuffix(".e_score_correction_bias") || hyperConnectionParameter(name)
  }
}
