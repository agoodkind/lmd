//
//  ChatMemoryEstimate+AffineLlama.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "AffineLlamaMemory")

extension ChatMemoryEstimate {
  struct AffineLlama {
    let hidden: Int64
    let kv: Int64
    let inner: Int64
    let layers: Int64
    let vocabulary: Int64
    let group: Int64
    let pageSize = Int64(getpagesize())
    private let threadgroups: Int64 = 512

    init?(_ model: Model) throws {
      // Per-layer overrides and a separate vocabulary head change the matrix inventory.
      guard model.modelType == "llama", model.tieWordEmbeddings == .bool(true),
        case .object(let settings) = model.quantization,
        settings.keys.allSatisfy(["bits", "group_size", "groupSize", "mode"].contains),
        settings["bits"] == .int(Limits.fourBits),
        settings["mode"] == nil || settings["mode"] == .string("affine"),
        case .int(let size) = settings["group_size"] ?? settings["groupSize"],
        let intermediate = model.intermediateSize, !model.unknownPrecision
      else { return nil }
      let largeGroup: Int64 = 128
      let supportedGroups = Limits.groupSizes + [largeGroup]
      group = Int64(size)
      guard supportedGroups.contains(group), try model.elementBytes() == Limits.halfBytes,
        model.hiddenSize.isMultiple(of: group), intermediate.isMultiple(of: group),
        try product(model.dimension, model.numAttentionHeads) == model.hiddenSize
      else { return nil }
      hidden = model.hiddenSize
      kv = try product(model.dimension, model.heads)
      inner = intermediate
      layers = model.numHiddenLayers
      vocabulary = model.vocabSize
    }

    // Each affine row has two weights per byte plus one scale and bias per group.
    private func matrix(_ rows: Int64, _ columns: Int64) throws -> Int64 {
      let elements = try product(rows, columns)
      let packed = try allocated(elements / Limits.pair)
      let scales = try allocated(product(elements / group, Limits.halfBytes))
      return try sum(packed, product(Limits.pair, scales))
    }

    private func allocated(_ bytes: Int64) throws -> Int64 {
      try sum(bytes, allocatorPadding([bytes], pageSize: pageSize))
    }

    func weightExcess(over directory: Int64) throws -> Int64 {
      let norm = try allocated(product(hidden, Limits.halfBytes))
      let layer = try sum(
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
      log.debug("memory.affine_llama_prefill bytes=\(peak, privacy: .public)")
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
      var count = min(threadgroups / tiles, input / group)
      while count > 1, !input.isMultiple(of: count * group) { count -= 1 }

      let naxTile: Int64 = 64
      let alignment = max(group, naxTile)
      if output.isMultiple(of: naxTile), input.isMultiple(of: Limits.pair * alignment) {
        let groups = try product(sum(rows, naxTile - 1) / naxTile, output / naxTile)
        let maximumGroups: Int64 = 256
        let minimumWidth: Int64 = 256
        let maximumSplits: Int64 = 4
        var split: Int64 = 1
        while split < maximumSplits, groups <= maximumGroups / (split * Limits.pair),
          input.isMultiple(of: split * Limits.pair * alignment),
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

  static func affinePadding(target: Model, bytes: Int64, draft: Model?, draftBytes: Int64) throws
    -> Int64?
  {
    let main = try AffineLlama(target)?.weightExcess(over: bytes)
    let extra = try draft.flatMap { try AffineLlama($0)?.weightExcess(over: draftBytes) }
    guard main != nil || extra != nil else { return nil }
    return try sum(main ?? 0, extra ?? 0)
  }
}
