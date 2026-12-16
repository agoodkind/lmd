//
//  ChatMemoryEstimate+Decisions.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "DecisionMemoryEstimate")

extension ChatMemoryEstimate {
  private struct Decision: Decodable {
    let formatID: String?
    let attentionMode: String?
    let readoutDtype: String?

    func validate(_ options: ChatLoadOptions?) throws {
      if let attentionMode, !["causal", "noncausal_full_attention"].contains(attentionMode) {
        throw EstimationError.invalid("Check the Decision 3.0 attention mode.")
      }
      guard let options else { return }
      guard options.speculation == nil, options.draftModel == nil, options.adapter == nil,
        !options.turboKV, !options.languageOnly, !options.streamExperts, !options.preemption,
        options.kvBits == nil, options.recurrentSnapshot != .int8,
        options.stateFormat != .bf16, options.kvFormat == nil, options.activeKVDiskMB == nil,
        options.prefillBackend == nil || options.prefillBackend == .mlx
      else {
        throw EstimationError.invalid("Load Decision 3.0 without generation options or adapters.")
      }
    }

    var precision: Int64 {
      get throws {
        switch readoutDtype {
        case "bfloat16": Limits.halfBytes
        case nil, "float32": Limits.floatBytes
        default: throw EstimationError.invalid("Check the Decision 3.0 readout precision.")
        }
      }
    }

    enum CodingKeys: String, CodingKey {
      case attentionMode = "attention_mode"
      case formatID = "format_id"
      case readoutDtype = "readout_dtype"
    }
  }

  public static func estimateDecision(
    metadata: Data,
    decision: Data,
    modelBytes: Int64,
    contextLength: Int?,
    options: ChatLoadOptions?
  ) throws -> ChatMemoryEstimate? {
    let head = try JSONDecoder().decode(Decision.self, from: decision)
    guard head.formatID == "d3-code-readout-v1" else { return nil }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    guard try decoder.decode(Discriminator.self, from: metadata).modelType == "qwen3_5",
      try decoder.decode(Envelope.self, from: metadata).visionConfig != nil
    else { throw EstimationError.invalid("Decision 3.0 requires a Qwen3.5 vision backbone.") }
    var target = try Model.read(metadata)
    guard target.modelType == "qwen3_5_text" || target.modelType == "qwen3_5",
      let maximum = target.maxPositionEmbeddings, maximum > 0,
      let intermediate = target.intermediateSize, intermediate > 0
    else { throw EstimationError.invalid("Check the Decision 3.0 text dimensions.") }
    let batchLimit = 1_048_576
    let length = min(contextLength ?? maximum, maximum, batchLimit)
    let step = options?.prefillSize ?? Limits.defaultPrefill
    let slots = options?.parallel ?? 1
    guard length > 0, step > 0, slots > 0, modelBytes > 0 else {
      throw EstimationError.invalid("Check the Decision 3.0 context, weights and slot count.")
    }
    try head.validate(options)
    let precision = try head.precision

    let unknown = target.unknownPrecision
    if unknown { target.dtype = "float32" }
    let bytes = try target.elementBytes()
    let layout = try target.cacheLayout(bytes: bytes)
    let active = Int64(length)
    let cache = layout.fixed

    // The readout projects the final hidden state onto 255 codes. MLX never evaluates
    // the vocabulary projection. The stored head and its MLX copy overlap during scoring.
    let codes: Int64 = 255
    let projection = try product(codes, target.hiddenSize, precision)
    let workspace = try DecisionWorkspace(
      target: target, bytes: bytes, intermediate: intermediate)
    // D3 groups narrow FP32 heads into at least thirteen query rows on Metal.
    let headWidth: Int64 = 32
    let matrixRows: Int64 = 13
    let minimum = bytes == Limits.floatBytes && target.dimension == headWidth ? matrixRows : 1
    let work = try workspace.peak(tokens: active, window: max(minimum, Int64(step)), layout: layout)
    // SwiftLM serializes scoring across all requests for this model.
    let scoring = try decisionPrefill(metadata: metadata, tokens: active, bytes: bytes, text: work)
    let prefill = try sum(projection, max(scoring, projection))
    let total = try sum(modelBytes, cache, prefill)
    log.debug("decision.estimated bytes=\(total, privacy: .public)")
    return ChatMemoryEstimate(
      modelBytes: modelBytes,
      allocatorPaddingBytes: nil,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: cache,
      draftCacheBytes: 0,
      promptSnapshotBytes: nil,
      historySnapshotBytes: nil,
      prefillBytes: prefill,
      decodeBytes: 0,
      totalBytes: total,
      parallel: 1,
      contextLength: length,
      kvBits: Int(bytes * Limits.bitsPerByte),
      isLowerBound: unknown)
  }

  // Metal keeps inputs and sibling buffers alive until the command completes. Each
  // synchronous attention query window ends one such interval in the D3 forward pass.
  struct DecisionWorkspace {
    let model: Model
    let hidden: Int64
    let queries: Int64
    let keys: Int64
    let recurrent: Int64
    let projections: Int64
    let tail: Int64
    let scorePair: Int64

    init(target: Model, bytes: Int64, intermediate: Int64) throws {
      model = target
      hidden = try product(target.hiddenSize, bytes)
      queries = try product(target.numAttentionHeads, target.dimension, bytes)
      keys = try product(target.heads, target.dimension, bytes)
      // Gate and up projections can overlap the SwiGLU output before buffer reuse.
      let feedForwardBuffers: Int64 = 3
      let mlp = try product(feedForwardBuffers, intermediate, bytes)
      recurrent = try Self.linearBuffers(target, bytes: bytes, mlp: mlp)
      // Q, gate, K, V, contiguous queries and the two halves of the rotary products.
      let halves = try sum(queries, keys) / Limits.pair
      let rotaryProducts: Int64 = 5
      let positionAxes: Int64 = 3
      let rotation = try product(halves, rotaryProducts)
      let positions = try product(
        Limits.floatBytes, sum(product(target.dimension, rotaryProducts), positionAxes))
      let cast = try bytes == Limits.halfBytes ? product(Limits.pair, target.dimension, bytes) : 0
      projections = try sum(
        hidden, queries, queries, queries, product(Limits.pair, keys), rotation, positions, cast)
      tail = try sum(product(Limits.pair, queries), hidden, hidden, hidden, mlp)
      // Unfused attention can materialize scores, probabilities and a Boolean mask.
      scorePair = try sum(product(Limits.pair, target.numAttentionHeads, bytes), 1)
    }

    private static func linearBuffers(_ target: Model, bytes: Int64, mlp: Int64) throws -> Int64 {
      guard let keyHeads = target.linearNumKeyHeads, let valueHeads = target.linearNumValueHeads,
        let keyWidth = target.linearKeyHeadDim, let valueWidth = target.linearValueHeadDim
      else { return 0 }
      let pair = try product(Limits.pair, keyHeads, keyWidth)
      let values = try product(valueHeads, valueWidth)
      // Reserve the projection, concatenation, convolution and SiLU output independently.
      let qkvStages: Int64 = 4
      let valueBuffers: Int64 = 3
      let residualBuffers: Int64 = 4
      let qkv = try product(qkvStages, sum(pair, values))
      let vectors = try sum(
        qkv, pair, product(valueBuffers, values), product(Limits.pair, valueHeads))
      let residuals = try product(residualBuffers, target.hiddenSize, bytes)
      let gates = try product(Limits.pair, valueHeads, Limits.floatBytes)
      let casts =
        try bytes == Limits.halfBytes
        ? product(Limits.floatBytes, sum(pair, product(Limits.pair, values))) : 0
      return try sum(product(vectors, bytes), gates, residuals, mlp, casts)
    }

    func peak(tokens: Int64, window: Int64, layout: Layout) throws -> Int64 {
      let rows = min(tokens, window)
      let scores = try product(rows, scorePair)
      let linearCount = model.numHiddenLayers - layout.attention
      let blocks = try product(linearCount, recurrent)
      let full = try sum(projections, tail, queries, scores)
      // Any shorter question can fit in one pass without an intermediate evaluation.
      let single = try product(rows, sum(hidden, blocks, product(layout.attention, full)))
      guard layout.attention > 0 else { return try product(tokens, sum(hidden, blocks)) }
      guard tokens > rows else { return single }

      let runs = linearRuns()
      let tile = try product(rows, queries)
      let boundary = try sum(tail, queries)
      let first = try product(runs.first, recurrent)
      let middle = try sum(boundary, product(runs.middle, recurrent))
      let prior = layout.attention > 1 ? max(first, middle) : first
      let entering = try product(tokens, sum(hidden, prior, projections, scores))
      let queryBuffers: Int64 = 4
      let retained = try sum(
        hidden, product(queryBuffers, queries), product(Limits.pair, keys), scores)
      let later = try sum(product(tokens, retained), tile)
      let ending = try product(tokens, sum(boundary, product(runs.last, recurrent), hidden))
      return try max(single, sum(entering, product(Limits.pair, tile)), later, ending)
    }

    private struct Runs {
      let first: Int64
      let middle: Int64
      let last: Int64
    }

    private func linearRuns() -> Runs {
      guard let schedule = model.layerTypes else {
        let interval = model.fullAttentionInterval ?? Limits.fullAttentionInterval
        return Runs(
          first: interval - 1, middle: interval - 1, last: model.numHiddenLayers % interval)
      }
      var first: Int64?
      var longest: Int64 = 0
      var count: Int64 = 0
      for layer in schedule {
        if layer == "linear_attention" {
          count += 1
        } else {
          if first == nil { first = count } else { longest = max(longest, count) }
          count = 0
        }
      }
      return Runs(first: first ?? 0, middle: longest, last: count)
    }
  }
}
