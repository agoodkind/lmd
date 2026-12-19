//
//  ChatMemoryEstimate+MiMo.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLLM
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "MiMoMemoryEstimate")

extension ChatMemoryEstimate {
  enum ConvertedText: String {
    case deepSeek = "deepseek_v4"
    case glm = "glm5_next"
    case glmText = "glm5_next_text"
    case kimiK3 = "kimi_k3"
    case kimiK31 = "kimi_k31"
    case miMo = "mimo_v2"
    case miniMax = "minimax_m3"
    case miniMaxVL = "minimax_m3_vl"
    case v41 = "deepseek_v41"
    case v41Text = "deepseek_v41_text"

    var isMiniMax: Bool { self == .miniMax || self == .miniMaxVL }
    var isGLM5Next: Bool { self == .glm || self == .glmText }
    var usesIndexedText: Bool {
      self == .deepSeek || isMiniMax || self == .v41 || self == .v41Text || isGLM5Next
        || self == .kimiK3 || self == .kimiK31
    }
  }

  static func isMiMoV2(_ data: Data) -> Bool { convertedText(data) == .miMo }

  static func convertedText(_ data: Data) -> ConvertedText? {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    do {
      return try ConvertedText(rawValue: decoder.decode(Discriminator.self, from: data).modelType)
    } catch {
      // Other checkpoint layouts retain their own metadata validation.
      log.debug("chat.unrecognized_metadata error=\(error.localizedDescription, privacy: .public)")
      return nil
    }
  }

  public static func defaultMLX(_ model: ModelDescriptor) throws -> Self? {
    guard model.kind == .chat, !model.path.lowercased().hasSuffix(".gguf") else { return nil }
    let path = URL(fileURLWithPath: model.path).appendingPathComponent("config.json")
    guard FileManager.default.isReadableFile(atPath: path.path) else { return nil }
    let metadata = try Data(contentsOf: path)
    guard
      try convertedText(metadata) != nil || isDeepseekOCR2(metadata)
        || isGLM45VisionMoE(metadata) || isUnlimitedOCR(metadata)
    else { return nil }
    return try estimateMLX(model: model, config: .default, metadata: metadata, draftMetadata: nil)
  }

  struct MiMoV2 {
    private struct Geometry: Decodable {
      let hybridLayerPattern: [Int]
      let moeLayerFreq: [Int]
      let nRoutedExperts: Int64?
      let slidingWindowSize: Int64
      let vHeadDim: Int64
      let swaNumAttentionHeads: Int64
      let swaNumKeyValueHeads: Int64
      let swaHeadDim: Int64
      let swaVHeadDim: Int64
      let addFullAttentionSinkBias: Bool
      let addSwaAttentionSinkBias: Bool
    }

    private(set) var model: Model
    private let full: Attention
    private let sliding: Attention
    private let window: Int64
    private let experts: Int64
    private let dense: Bool
    private let streaming: Bool

    init(_ metadata: Data, streaming: Bool = false) throws {
      self.streaming = streaming
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      do {
        model = try decoder.decode(Model.self, from: metadata)
        let geometry = try decoder.decode(Geometry.self, from: metadata)
        guard let width = model.headDim, width > 0, width <= Int32.max,
          geometry.swaHeadDim > 0, geometry.swaHeadDim <= Int32.max
        else { throw EstimationError.invalid("Check the MiMo V2 rotary widths.") }
        let config = try JSONDecoder().decode(MiMoV2FlashConfiguration.self, from: metadata)
        try config.validateModelConfiguration()
        window = geometry.slidingWindowSize
        dense = geometry.moeLayerFreq.contains(0)
        experts = geometry.moeLayerFreq.contains(1) ? geometry.nRoutedExperts ?? 0 : 0
        let local = Int64(geometry.hybridLayerPattern.count { $0 == 1 })
        full = Attention(
          layers: model.numHiddenLayers - local,
          queries: model.numAttentionHeads,
          heads: model.heads,
          key: width,
          value: geometry.vHeadDim,
          sinks: geometry.addFullAttentionSinkBias)
        sliding = Attention(
          layers: local,
          queries: geometry.swaNumAttentionHeads,
          heads: geometry.swaNumKeyValueHeads,
          key: geometry.swaHeadDim,
          value: geometry.swaVHeadDim,
          sinks: geometry.addSwaAttentionSinkBias)
      } catch {
        throw EstimationError.invalid("Check the converted MiMo V2 configuration. \(error)")
      }
    }

    mutating func accountForStorage(float32: Bool) throws {
      // A wider projection or mixed FP16 and BF16 weights can promote later activations.
      if float32, try model.elementBytes() < Limits.floatBytes { model.dtype = "float32" }
    }

    func validate(_ options: ChatLoadOptions?, context: Int?, kvBits: Int?) throws {
      if streaming {
        guard experts > 0, let options, (options.parallel ?? 1) == 1,
          options.streamExperts, options.supportsExpertStreaming,
          options.kvBits == nil, options.cluster == nil, options.adapter == nil,
          let context, let maximum = model.maxPositionEmbeddings, context <= maximum
        else {
          throw EstimationError.invalid(
            "Choose a MiMo V2 expert checkpoint with native attention and a supported context.")
        }
      }
      guard options?.kvFormat == nil, options?.stateFormat != .bf16,
        options?.recurrentSnapshot != .int8, options?.activeKVDiskMB == nil,
        options?.usesDFlash != true, options?.prefillBackend != .specPrefill
      else {
        throw EstimationError.invalid("Use native MiMo V2 text attention and prompt processing.")
      }
      guard options?.turboKV != true || (full.layers > 0 && full.key == full.value && !full.sinks)
      else {
        throw EstimationError.invalid(
          "TurboQuant requires equal full-attention key and value widths without sinks.")
      }
      if options?.kvBits != nil || kvBits != nil {
        guard context == nil, full.layers > 0, !full.sinks, full.group != nil,
          (options?.promptCacheDiskMB ?? 0) == 0, options?.turboKV != true
        else {
          throw EstimationError.invalid(
            "Use affine MiMo V2 only on unbounded full attention without sinks or disk snapshots.")
        }
      }
    }

    func costs(tokens: Int64, step: Int64, bits: Int, bounded: Bool, promptCaching: Bool) throws
      -> Costs
    {
      guard tokens > 0 else { return Costs(cache: 0, prefill: 0, decode: 0) }
      let bytes = try model.unknownPrecision ? Limits.floatBytes : model.elementBytes()
      let chunk = min(step, tokens)
      let nativeBits = Int(bytes * Limits.bitsPerByte)
      let aligned = try targetRows(
        tokens: tokens, bits: nativeBits, rotating: bounded, step: step, dflashBlock: nil)
      let uneven = !step.isMultiple(of: Limits.cacheStep) && !Limits.cacheStep.isMultiple(of: step)
      let rows =
        try !bounded && uneven && step < tokens && tokens > Limits.cacheStep
        ? sum(tokens, Limits.cacheStep - 1) : aligned
      // A rotating layer appends a complete chunk to the previous window minus one row.
      let retained = min(tokens, window)
      let temporary = min(tokens, try sum(window, chunk - 1))
      let localRows = max(min(aligned, window), temporary)
      let localCache = try sliding.cache(rows: localRows, bytes: bytes)
      let native = try full.cache(rows: rows, bytes: bytes)
      let affine = Limits.affineBits.contains(bits)
      let global =
        try affine
        ? full.affine(rows: cacheRows(tokens, bits: bits), bytes: bytes, bits: bits) : native
      let cache = try sum(global, localCache)

      func workspace(_ length: Int64, _ local: Int64) throws -> Int64 {
        let globalWork = try full.workspace(rows: length, history: tokens, bytes: bytes)
        let localWork = try sliding.workspace(rows: length, history: local, bytes: bytes)
        let residual = try product(length, model.hiddenSize, bytes)
        let logits = try product(length, model.vocabSize, bytes)
        let mlp = try feedForward(length: length, bytes: bytes)
        return try sum(residual, max(mlp, logits, sum(globalWork, localWork)))
      }
      // Cache growth and deferred affine conversion can retain the previous native tensors.
      let overlap = try sum(native, localCache)
      var costs = try Costs(
        cache: cache,
        prefill: sum(overlap, workspace(chunk, temporary)),
        decode: sum(cache, workspace(1, retained)))
      if streaming {
        let output = try expertOutputBytes(tokens: chunk, width: model.hiddenSize)
        costs.prefill = try sum(costs.prefill, output)
      }
      if promptCaching, !affine, tokens > 1 {
        let saved = try sum(
          full.cache(rows: tokens - 1, bytes: bytes), sliding.cache(rows: localRows, bytes: bytes))
        costs.snapshots = SnapshotCosts(prompt: saved, history: 0)
      }
      log.debug("mimo.estimated cache=\(cache, privacy: .public)")
      return costs
    }

    private func feedForward(length: Int64, bytes: Int64) throws -> Int64 {
      // SwiGLU allocates the gate, up projection and activation product.
      let activationCount: Int64 = 3
      let ordinary =
        try dense ? product(length, model.intermediateSize ?? 0, activationCount, bytes) : 0
      guard experts > 0, let active = model.numExpertsPerTok, let inner = model.moeIntermediateSize
      else { return ordinary }
      let routes = try product(length, active)
      let scores = try product(length, experts, Limits.floatBytes, Limits.pair)
      // The streaming reservation already covers one chunk of routed projections. The
      // router still selects experts for the whole step and retains their IDs and scores.
      if streaming {
        let selected = try product(routes, Limits.floatBytes, Limits.pair)
        return try max(ordinary, sum(scores, selected))
      }
      let activations = try product(routes, inner, activationCount, bytes)
      // Sorted expert dispatch gathers the inputs and restores row order after the down projection.
      let grouped = try product(routes, model.hiddenSize, bytes)
      let weighted = try product(routes, model.hiddenSize, Limits.floatBytes)
      return try max(ordinary, sum(scores, activations, grouped, grouped, grouped, weighted))
    }
  }
}

// MARK: - ChatMemoryEstimate.MiMoV2

extension ChatMemoryEstimate.MiMoV2 {
  private struct Attention {
    let layers: Int64
    let queries: Int64
    let heads: Int64
    let key: Int64
    let value: Int64
    let sinks: Bool

    var group: Int64? {
      ChatMemoryEstimate.Limits.groupSizes.first { size in
        key.isMultiple(of: size) && value.isMultiple(of: size)
      }
    }

    func cache(rows: Int64, bytes: Int64) throws -> Int64 {
      guard layers > 0, rows > 0 else { return 0 }
      let keys = try ChatMemoryEstimate.product(heads, rows, key, bytes)
      let values = try ChatMemoryEstimate.product(heads, rows, value, bytes)
      let padding = try ChatMemoryEstimate.allocatorPadding(
        [keys, values], pageSize: Int64(getpagesize()))
      return try ChatMemoryEstimate.product(layers, ChatMemoryEstimate.sum(keys, values, padding))
    }

    func affine(rows: Int64, bytes: Int64, bits: Int) throws -> Int64 {
      guard let group else {
        throw ChatMemoryEstimate.EstimationError.invalid("Invalid MiMo V2 affine groups.")
      }
      let elements = try ChatMemoryEstimate.product(
        rows, heads, layers, ChatMemoryEstimate.sum(key, value))
      return try ChatMemoryEstimate.sum(
        ChatMemoryEstimate.product(elements / ChatMemoryEstimate.Limits.bitsPerByte, Int64(bits)),
        ChatMemoryEstimate.product(elements / group, ChatMemoryEstimate.Limits.pair, bytes))
    }

    func workspace(rows: Int64, history: Int64, bytes: Int64) throws -> Int64 {
      guard layers > 0 else { return 0 }
      // Each sink contributes one score per query and head, without an extra value row.
      let columns = try ChatMemoryEstimate.sum(history, sinks ? 1 : 0)
      let scoreBuffers: Int64 = 3
      let scores = try ChatMemoryEstimate.product(
        layers, rows, columns, queries, scoreBuffers, ChatMemoryEstimate.Limits.floatBytes)
      let mask = try ChatMemoryEstimate.product(rows, history, Int64(MemoryLayout<Bool>.stride))
      let projections = try ChatMemoryEstimate.product(
        rows, ChatMemoryEstimate.sum(key, value), ChatMemoryEstimate.sum(queries, heads), bytes)
      return try ChatMemoryEstimate.sum(scores, mask, projections)
    }
  }
}
