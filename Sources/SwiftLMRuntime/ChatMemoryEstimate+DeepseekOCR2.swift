//
//  ChatMemoryEstimate+DeepseekOCR2.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import SwiftLMCore

private let log = AppLogger.logger(category: "DeepseekOCR2MemoryEstimate")

extension ChatMemoryEstimate {
  static func isDeepseekOCR2(_ metadata: Data) throws -> Bool {
    struct Declaration: Decodable {
      let modelType: String?
      let architectures: [String]?
    }
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let declaration = try decoder.decode(Declaration.self, from: metadata)
    return declaration.modelType == "deepseekocr_2"
      || DeepseekOCR2VisionConfiguration.matches(
        modelType: declaration.modelType,
        architectures: declaration.architectures)
  }

  static func estimateDeepseekOCR2(
    model: ModelDescriptor, config: ModelLoadConfig, metadata: Data
  ) throws -> Self {
    try validateDeepseekOCR2Options(config.chat)
    guard model.capabilities.vision else {
      throw EstimationError.invalid("Provide a DeepSeek-OCR-2 page processor and its image token.")
    }
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    let geometry = try decoder.decode(DeepseekOCR2VisionConfiguration.self, from: metadata)
    let context = min(config.contextLength ?? geometry.contextLimit, geometry.contextLimit)
    let prefill = config.chat?.prefillSize ?? Limits.defaultPrefill
    let slots = config.chat?.parallel ?? 1
    guard context > geometry.pageSlots + 1, prefill > 0, slots > 0 else {
      throw EstimationError.invalid(
        "Allow room for the DeepSeek-OCR-2 page and prompt in the context.")
    }
    let workspace = DeepseekOCR2Workspace(geometry: geometry, tokens: Int64(context))
    let parallel = Int64(slots)
    let cache = try product(parallel, workspace.cache())
    let preparing = try sum(
      workspace.vision(), workspace.decoder(rows: Int64(min(context, prefill))))
    let prefillBytes = try product(parallel, preparing)
    let decodeBytes = try product(parallel, workspace.decoder(rows: 1))
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let weights = try deepseekOCR2Weights(in: directory)
    let peak = max(weights.loading, prefillBytes, decodeBytes)
    let total = try sum(weights.payload, weights.padding, cache, peak)
    log.debug("memory.deepseek_ocr2_estimated bytes=\(total, privacy: .public)")
    return Self(
      modelBytes: weights.payload,
      allocatorPaddingBytes: weights.padding,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: cache,
      draftCacheBytes: 0,
      promptSnapshotBytes: nil,
      historySnapshotBytes: nil,
      prefillBytes: prefillBytes,
      decodeBytes: decodeBytes,
      totalBytes: total,
      parallel: slots,
      contextLength: context,
      kvBits: Int(Limits.floatBytes * Limits.bitsPerByte),
      isLowerBound: false)
  }

  private static func validateDeepseekOCR2Options(_ options: ChatLoadOptions?) throws {
    guard let options else { return }
    guard !options.languageOnly, !options.usesDFlash, options.speculation == nil,
      options.draftModel == nil, options.adapter == nil, !options.streamExperts,
      !options.preemption,
      options.cluster == nil, options.prefillBackend == nil || options.prefillBackend == .mlx
    else {
      throw EstimationError.invalid("Use ordinary MLX page generation for DeepSeek-OCR-2.")
    }
    guard !options.turboKV, options.kvBits == nil, options.kvFormat == nil,
      options.activeKVDiskMB == nil, options.stateFormat != .bf16,
      options.recurrentSnapshot != .int8, (options.promptCacheDiskMB ?? 0) == 0
    else {
      throw EstimationError.invalid("Use the native DeepSeek-OCR-2 cache without disk snapshots.")
    }
  }

  private struct DeepseekOCR2Weights {
    let payload: Int64
    let padding: Int64
    let loading: Int64
  }

  private static func deepseekOCR2Weights(in directory: URL) throws -> DeepseekOCR2Weights {
    var raw = false
    func validate(name: String, dtype: String?, shape _: [Int]?, bytes _: Int64) throws {
      guard let dtype, ["BF16", "F16", "F32"].contains(dtype) else {
        throw EstimationError.invalid("Use floating-point DeepSeek-OCR-2 tensors.")
      }
      if name.hasPrefix("model.") || name.hasPrefix("lm_head.") { raw = true }
    }
    let tensors = try safetensorSizes(in: directory, validate: validate)
    guard !tensors.isEmpty else {
      throw EstimationError.invalid("Provide the DeepSeek-OCR-2 safetensors shards.")
    }
    let sizes = Array(tensors.values)
    let payload = try sizes.reduce(0) { try sum($0, $1) }
    let padding = try allocatorPadding(sizes, pageSize: Int64(getpagesize()))
    // Raw exports stack the routed experts and transpose SAM convolution weights.
    let loading = try raw ? sum(payload, padding) : 0
    return DeepseekOCR2Weights(payload: payload, padding: padding, loading: loading)
  }

  struct DeepseekOCR2Workspace {
    let geometry: DeepseekOCR2VisionConfiguration
    let tokens: Int64
    private let scalar = Limits.floatBytes
    private let rgb: Int64 = 3
    private let patchSide: Int64 = 16
    private let patchToQueryStride: Int64 = 64

    func cache() throws -> Int64 {
      let decoder = geometry.decoderDimensions
      let page: Int64 = 256
      let reserved = try sum(tokens, page - 1) / page * page
      let headBuffers = try product(Int64(decoder.heads), Int64(decoder.headWidth), Limits.pair)
      return try product(Int64(decoder.layers), reserved, headBuffers, scalar)
    }

    func decoder(rows: Int64) throws -> Int64 {
      let decoder = geometry.decoderDimensions
      let experts = geometry.expertDimensions
      let width = Int64(geometry.outputWidth)
      let scores = try product(rows, tokens, Int64(decoder.heads), Limits.pair, scalar)
      let dense = try product(Int64(decoder.intermediate), Limits.pair + 1)
      let active = try sum(Int64(experts.routes), Int64(experts.shared))
      let routed = try product(active, Int64(experts.intermediate), Limits.pair + 1)
      let expertRows = try sum(Int64(experts.count), product(active, width))
      let stateCopies: Int64 = 12
      let widthBuffers = try sum(product(width, stateCopies), expertRows, max(dense, routed))
      let activations = try product(rows, widthBuffers, scalar)
      let forwards = try product(Int64(decoder.layers), sum(scores, activations))
      let logits = try product(Int64(geometry.vocabularySize), scalar)
      // Cache growth can keep the previous backing storage alive during a forward.
      return try sum(forwards, logits, cache())
    }

    func vision() throws -> Int64 {
      let page = Int64(geometry.pageSize)
      let local = Int64(DeepseekOCR2VisionConfiguration.localTileSize)
      let cropPageSize = 1_024
      let tileCount =
        geometry.pageSize == cropPageSize
        ? Int64(DeepseekOCR2VisionConfiguration.maximumLocalTiles) : 0
      let pixels = try sum(product(page, page), product(tileCount, local, local))
      let pagePixels = try product(pixels, rgb, scalar, Limits.pair)
      let source = try product(
        Int64(DeepseekOCR2VisionConfiguration.maximumSourcePixels), scalar, Limits.pair)
      let maximumRequestBytes: Int64 = 104_857_600
      let requestCopies = try product(maximumRequestBytes, Limits.pair)
      let localRows = try product(tileCount, Int64(DeepseekOCR2VisionConfiguration.localTileSlots))
      let projected = try product(
        sum(Int64(geometry.pageSlots), localRows), Int64(geometry.outputWidth), scalar, Limits.pair)
      return try sum(
        source, requestCopies, pagePixels, projected, sam(page: page), queries(page: page))
    }

    private func sam(page: Int64) throws -> Int64 {
      let dimensions = geometry.samDimensions
      let side = page / patchSide
      let window = Int64(dimensions.window)
      let padded = try sum(side, window - 1) / window * window
      let patches = try product(padded, padded)
      let stateCopies: Int64 = 20
      let hidden = try product(patches, Int64(dimensions.width), stateCopies, scalar)
      let convolutions = try product(
        patches, sum(Int64(dimensions.neck), Int64(dimensions.downsample)), Limits.pair, scalar)
      let scoreBuffers: Int64 = 6
      let globalScores = try product(Int64(dimensions.heads), side, side, side, side)
      let windowScores = try product(Int64(dimensions.heads), patches, window, window)
      let elements = min(
        Int64(DeepseekOCR2VisionConfiguration.samScoreElements), max(globalScores, windowScores))
      let attention = try product(elements, scoreBuffers, scalar)
      return try sum(hidden, convolutions, attention)
    }

    private func queries(page: Int64) throws -> Int64 {
      let grid = page / patchToQueryStride
      let rows = try product(grid, grid, Limits.pair)
      let query = geometry.queryDimensions
      // The encoder evaluates each layer before starting the next.
      let states: Int64 = 12
      let gateBuffers: Int64 = 3
      let width = try sum(
        product(Int64(geometry.width), states), product(Int64(query.intermediate), gateBuffers))
      return try sum(
        product(rows, width, scalar),
        product(Int64(query.heads + 1), rows, rows, scalar, Limits.pair))
    }
  }
}
