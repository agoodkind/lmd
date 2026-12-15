//
//  ChatMemoryEstimate+QuantizedLlama.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "QuantizedLlamaMemory")

extension ChatMemoryEstimate {
  struct QuantizedLlama {
    let hidden: Int64
    let kv: Int64
    let inner: Int64
    let layers: Int64
    let vocabulary: Int64
    let group: Int64
    let weightsPerByte: Int64
    let affine: Bool
    let attentionBias: Bool
    let mlpBias: Bool
    let pageSize = Int64(getpagesize())
    private let threadgroups: Int64 = 512

    private static func uniformMatrices(_ settings: [String: JSONValue]) -> Bool {
      for (name, value) in settings {
        if ["bits", "group_size", "groupSize", "mode"].contains(name) { continue }
        // The converter explicitly skips normalization and rotary embeddings.
        guard value == .bool(false) else { return false }
        if name == "model.norm" { continue }
        let module = name.replacingOccurrences(of: "_", with: "").lowercased()
        guard
          module.wholeMatch(
            of: /model\.layers\.[0-9]+\.(inputlayernorm|postattentionlayernorm|selfattn\.rope)/
          ) != nil
        else { return false }
      }
      return true
    }

    init?(_ model: Model) throws {
      guard model.modelType == "llama",
        model.tieWordEmbeddings == nil || model.tieWordEmbeddings == .bool(true),
        case .object(let settings) = model.quantization,
        Self.uniformMatrices(settings),
        case .int(let bits) = settings["bits"], Limits.affineBits.contains(bits),
        case .int(let size) = settings["group_size"] ?? settings["groupSize"],
        let intermediate = model.intermediateSize, !model.unknownPrecision
      else { return nil }
      let largeGroup: Int64 = 128
      group = Int64(size)
      weightsPerByte = Limits.bitsPerByte / Int64(bits)
      switch settings["mode"] {
      case nil, .string("affine"):
        guard (Limits.groupSizes + [largeGroup]).contains(group) else { return nil }
        affine = true
      case .string("mxfp4") where bits == Limits.fourBits && group == Limits.smallGroup,
        .string("mxfp8") where bits == Limits.eightBits && group == Limits.smallGroup,
        .string("nvfp4") where bits == Limits.fourBits && group == Limits.nvGroup:
        affine = false
      default: return nil
      }
      guard try model.elementBytes() == Limits.halfBytes,
        model.hiddenSize.isMultiple(of: group), intermediate.isMultiple(of: group),
        try product(model.dimension, model.numAttentionHeads) == model.hiddenSize
      else { return nil }
      attentionBias = model.attentionBias == .bool(true)
      mlpBias = model.mlpBias == .bool(true)
      hidden = model.hiddenSize
      kv = try product(model.dimension, model.heads)
      inner = intermediate
      layers = model.numHiddenLayers
      vocabulary = model.vocabSize
    }

    // Affine groups store separate half-precision scales and biases. MX and NV use a byte scale.
    private func matrix(_ rows: Int64, _ columns: Int64) throws -> Int64 {
      let elements = try product(rows, columns)
      let packed = try allocated(elements / weightsPerByte)
      guard affine else { return try sum(packed, allocated(elements / group)) }
      let scales = try allocated(product(elements / group, Limits.halfBytes))
      return try sum(packed, product(Limits.pair, scales))
    }

    private func allocated(_ bytes: Int64) throws -> Int64 {
      try sum(bytes, allocatorPadding([bytes], pageSize: pageSize))
    }

    func weightExcess(over directory: Int64) throws -> Int64 {
      let norm = try allocated(product(hidden, Limits.halfBytes))
      // Linear biases remain separate from the quantization scales and biases.
      let attention =
        try attentionBias
        ? product(Limits.pair, sum(norm, allocated(product(kv, Limits.halfBytes)))) : 0
      let feedForward =
        try mlpBias
        ? sum(norm, product(Limits.pair, allocated(product(inner, Limits.halfBytes)))) : 0
      let layer = try sum(
        attention,
        feedForward,
        product(Limits.pair, matrix(hidden, hidden)),
        product(Limits.pair, matrix(kv, hidden)),
        product(Limits.pair, matrix(inner, hidden)),
        matrix(hidden, inner),
        product(Limits.pair, norm))
      let resident = try sum(matrix(vocabulary, hidden), product(layers, layer), norm)
      return max(0, resident - directory)
    }

    /// MLX retains input arrays until Metal finishes the command buffer. The Llama
    /// prefill evaluates all layers before it waits for the cache at a chunk boundary.
    func prefill(rows: Int64) throws -> Int64 {
      guard rows > 1 else { return 0 }
      // Split-K partitions depend on the number of output tiles. A shorter final
      // chunk can allocate more scratch than the configured maximum chunk.
      let tile: Int64 = 32
      let lastSplit = tile * threadgroups / Limits.pair
      var peak = try chunk(rows)
      var length = tile
      while length < rows, length <= lastSplit {
        peak = try max(peak, chunk(length))
        length += tile
      }
      log.debug("memory.quantized_llama_prefill bytes=\(peak, privacy: .public)")
      return peak
    }

    private func chunk(_ rows: Int64) throws -> Int64 {
      func activation(_ width: Int64) throws -> Int64 {
        try allocated(product(rows, width, Limits.halfBytes))
      }
      // Two RMS norms, Q, rotated Q, attention, output and down projections.
      // Residual additions and fused SwiGLU can reuse their projection buffers.
      let hiddenBuffers: Int64 = 7
      let kvBuffers: Int64 = 3  // K, rotated K and V
      let vectors = try sum(
        product(hiddenBuffers, activation(hidden)),
        product(kvBuffers, activation(kv)),
        product(Limits.pair, activation(inner)))
      let scratch = try sum(
        product(Limits.pair, partials(rows, hidden, hidden)),
        product(Limits.pair, partials(rows, kv, hidden)),
        product(Limits.pair, partials(rows, inner, hidden)),
        partials(rows, hidden, inner))
      return try sum(
        matrix(rows, hidden), activation(hidden), product(layers, sum(vectors, scratch)))
    }

    // Match qmm_splitk and qmm_nax_k_partitions in MLX's Metal quantized.cpp.
    // The two kernels use different tile widths. Only one runs for each projection.
    private func partials(_ rows: Int64, _ output: Int64, _ input: Int64) throws -> Int64 {
      let minimumRows: Int64 = 6
      guard rows >= minimumRows else { return 0 }
      let tile: Int64 = 32
      let tiles = try product(sum(rows, tile - 1) / tile, sum(output, tile - 1) / tile)
      let alignment = max(group, tile)
      var count = min(threadgroups / tiles, input / alignment)
      while count > 1, !input.isMultiple(of: count * alignment) { count -= 1 }

      let naxTile: Int64 = 64
      let naxAlignment = max(group, naxTile)
      if output.isMultiple(of: naxTile), input.isMultiple(of: Limits.pair * naxAlignment) {
        let groups = try product(sum(rows, naxTile - 1) / naxTile, output / naxTile)
        let maximumGroups: Int64 = 256
        let minimumWidth: Int64 = 256
        let maximumSplits: Int64 = 4
        var split: Int64 = 1
        while split < maximumSplits, groups <= maximumGroups / (split * Limits.pair),
          input.isMultiple(of: split * Limits.pair * naxAlignment),
          input / (split * Limits.pair) >= minimumWidth
        {
          split *= Limits.pair
        }
        count = max(count, split)
      }
      guard count > 1 else { return 0 }
      return try allocated(product(count, rows, output, Limits.floatBytes))
    }
  }

  static func llamaPadding(target: Model, bytes: Int64, draft: Model?, draftBytes: Int64) throws
    -> Int64?
  {
    let main = try QuantizedLlama(target)?.weightExcess(over: bytes)
    let extra = try draft.flatMap { try QuantizedLlama($0)?.weightExcess(over: draftBytes) }
    guard main != nil || extra != nil else { return nil }
    return try sum(main ?? 0, extra ?? 0)
  }
}
