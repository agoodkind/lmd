//
//  ChatMemoryEstimate+UnlimitedOCR.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import SwiftLMCore

private let log = AppLogger.logger(category: "UnlimitedOCRMemoryEstimate")

extension ChatMemoryEstimate {
  static func isUnlimitedOCR(_ metadata: Data) throws -> Bool {
    struct Declaration: Decodable {
      let modelType: String?
      let architectures: [String]?
    }
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let declaration = try decoder.decode(Declaration.self, from: metadata)
    return declaration.modelType == "unlimited_ocr"
      || declaration.architectures?.contains("UnlimitedOCRForCausalLM") == true
  }

  static func estimateUnlimitedOCR(model: ModelDescriptor, config: ModelLoadConfig) throws -> Self {
    try validateUnlimitedOCROptions(config.chat)
    guard model.capabilities.vision else {
      throw EstimationError.invalid("Provide the Unlimited-OCR base processor and image tokenizer.")
    }
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let geometry = try UnlimitedOCRBase.inspect(directory: directory)
    let context = min(config.contextLength ?? geometry.context, geometry.context)
    let step = config.chat?.prefillSize ?? Limits.defaultPrefill
    let promptAndReplySlots = 2
    guard context > geometry.pageSlots + promptAndReplySlots, step > 0 else {
      throw EstimationError.invalid("Allow room for the Unlimited-OCR page, prompt and reply.")
    }
    let workspace = UnlimitedOCRWorkspace(geometry: geometry, context: Int64(context))
    let cache = try workspace.cache()
    let prefill = try sum(
      workspace.vision(), workspace.decoder(rows: Int64(min(step, context))), cache)
    let decode = try sum(workspace.decoder(rows: 1), cache)
    let tensors = try safetensorSizes(in: directory, validate: validateUnlimitedOCRWeight)
    guard !tensors.isEmpty else {
      throw EstimationError.invalid("Provide the Unlimited-OCR safetensors shards.")
    }
    let sizes = Array(tensors.values)
    let payload = try sizes.reduce(0) { try sum($0, $1) }
    let padding = try allocatorPadding(sizes, pageSize: Int64(getpagesize()))
    // Loading can retain source weights, casts, and stacked experts at the same time.
    let loading = try product(sum(payload, padding), Limits.pair)
    let total = try sum(payload, padding, cache, max(loading, prefill, decode))
    log.debug("memory.unlimited_ocr_estimated bytes=\(total, privacy: .public)")
    return Self(
      modelBytes: payload,
      allocatorPaddingBytes: padding,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: cache,
      draftCacheBytes: 0,
      promptSnapshotBytes: nil,
      historySnapshotBytes: nil,
      prefillBytes: prefill,
      decodeBytes: decode,
      totalBytes: total,
      parallel: 1,
      contextLength: context,
      kvBits: Int(Limits.floatBytes * Limits.bitsPerByte),
      isLowerBound: false)
  }

  private static func validateUnlimitedOCROptions(_ options: ChatLoadOptions?) throws {
    guard let options else { return }
    guard !options.languageOnly, !options.usesDFlash, options.speculation == nil,
      options.draftModel == nil, options.adapter == nil, !options.streamExperts,
      !options.preemption, options.cluster == nil, (options.parallel ?? 1) == 1,
      options.prefillBackend == nil || options.prefillBackend == .mlx
    else {
      throw EstimationError.invalid("Use one ordinary MLX generation slot for Unlimited-OCR.")
    }
    guard !options.turboKV, options.kvBits == nil, options.kvFormat == nil,
      options.activeKVDiskMB == nil, options.stateFormat != .bf16,
      options.recurrentSnapshot != .int8, (options.promptCacheDiskMB ?? 0) == 0,
      (options.promptCacheEntries ?? 1) == 1
    else {
      throw EstimationError.invalid("Use the native Unlimited-OCR cache without disk snapshots.")
    }
  }

  private static func validateUnlimitedOCRWeight(
    name _: String, dtype: String?, shape _: [Int]?, bytes _: Int64
  ) throws {
    guard let dtype, ["BF16", "F16", "F32"].contains(dtype) else {
      throw EstimationError.invalid("Use floating-point Unlimited-OCR tensors.")
    }
  }

  struct UnlimitedOCRWorkspace {
    private static let feedForwardProjections: Int64 = 3
    private static let decoderHiddenCopies: Int64 = 16
    private static let decodedSourceCopies: Int64 = 8
    private static let requestDecodeCopies: Int64 = 6
    private static let brokerBodyLimit: Int64 = 104_857_600
    private static let imageChannels: Int64 = 3
    private static let samPatchSize: Int64 = 16
    private static let samHiddenCopies: Int64 = 20
    private static let samAttentionTileElements: Int64 = 8_388_608
    private static let samAttentionCopies: Int64 = 6
    private static let clipPageStride: Int64 = 64
    private static let clipHiddenCopies: Int64 = 24
    private static let cropPixelCopies: Int64 = 8
    private static let cropProjectionCopies: Int64 = 4

    let geometry: UnlimitedOCRBase.Geometry
    let context: Int64

    func cache() throws -> Int64 {
      let decoder = geometry.decoder
      let step = Limits.cacheStep
      let capacity = try sum(context, Int64(geometry.generatedWindow))
      let allocated = try sum(capacity, step - 1) / step * step
      return try product(
        Int64(decoder.layers),
        allocated,
        Int64(decoder.heads),
        Int64(decoder.headWidth),
        Limits.pair,
        Limits.floatBytes)
    }

    func decoder(rows: Int64) throws -> Int64 {
      let decoder = geometry.decoder
      let feedForward = geometry.feedForward
      let scalar = Limits.floatBytes
      let width = Int64(decoder.width)
      let dense = try product(Self.feedForwardProjections, Int64(feedForward.dense))
      let active = try sum(Int64(feedForward.routed), Int64(feedForward.shared))
      let expertActivations = try product(
        Self.feedForwardProjections, Int64(feedForward.intermediate))
      let expertWorkspace = try product(active, sum(width, expertActivations))
      let expert = try sum(Int64(feedForward.experts), expertWorkspace)
      let hidden = try product(
        rows, sum(product(width, Self.decoderHiddenCopies), max(dense, expert)), scalar)
      let scores = try product(rows, context, Int64(decoder.heads), Limits.pair, scalar)
      let layers = try product(Int64(decoder.layers), sum(hidden, scores))
      let embeddings = try product(context, width, Limits.pair, scalar)
      let logits = try product(Int64(geometry.vocabulary), scalar)
      return try sum(layers, embeddings, logits)
    }

    func vision() throws -> Int64 {
      let page = Int64(geometry.pageSize)
      let scalar = Limits.floatBytes
      let source = try product(
        Int64(UnlimitedOCRBase.maximumSourcePixels), scalar, Self.decodedSourceCopies)
      let body = try sum(
        product(Self.brokerBodyLimit, Limits.pair),
        product(Int64(UnlimitedOCRBase.maximumRequestBytes), Self.requestDecodeCopies))
      let pagePixels = try product(page, page, Self.imageChannels, scalar, Limits.pair)
      let sam = geometry.sam
      let side = page / Self.samPatchSize
      let window = Int64(sam.window)
      let padded = try sum(side, window - 1) / window * window
      let patches = try product(padded, padded)
      let samHidden = try product(
        patches, Int64(sam.width), Self.samHiddenCopies, scalar, Int64(sam.layers))
      let convolutions = try product(
        patches, sum(Int64(sam.neck), Int64(sam.downsample)), Limits.pair, scalar)
      let samScores = try min(
        Self.samAttentionTileElements,
        max(
          product(Int64(sam.heads), side, side, side, side),
          product(Int64(sam.heads), patches, window, window)))
      let samAttention = try product(samScores, Self.samAttentionCopies, scalar)
      let clip = geometry.clip
      let clipSide = page / Self.clipPageStride
      let clipRows = try sum(product(clipSide, clipSide), 1)
      let clipHidden = try product(clipRows, Int64(clip.width), Self.clipHiddenCopies, scalar)
      let clipAttention = try product(Int64(clip.heads), clipRows, clipRows, Limits.pair, scalar)
      let clipLayers = try product(Int64(clip.layers), sum(clipHidden, clipAttention))
      return try sum(
        source, body, pagePixels, samHidden, convolutions, samAttention, clipLayers, crops())
    }

    private func crops() throws -> Int64 {
      guard let crops = geometry.crops else { return 0 }
      let side = Int64(crops.tileSize)
      let count = Int64(crops.maximumTiles)
      let scalar = Limits.floatBytes
      // The processor can retain the resized raster and every normalized tile at prefill.
      let pixels = try product(count, side, side, Self.imageChannels, scalar, Self.cropPixelCopies)
      let grid = side / Self.clipPageStride
      let rows = try product(count, grid, grid + 1)
      let projected = try product(
        rows, Int64(geometry.decoder.width), scalar, Self.cropProjectionCopies)
      return try sum(pixels, projected)
    }
  }
}
