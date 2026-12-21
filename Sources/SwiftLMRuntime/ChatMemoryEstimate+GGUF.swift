//
//  ChatMemoryEstimate+GGUF.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDGGUF
import MLXLLM
import SwiftLMCore

private let log = AppLogger.logger(category: "GGUFMemoryEstimate")

extension ChatMemoryEstimate {
  private static func inspectGGUF(_ url: URL, options: ChatLoadOptions?) throws -> GGUFModelInfo {
    let visionMTP = options?.usesVisionMTP == true
    let visionDFlash = options?.usesVisionDFlash == true
    let ordinary = options?.speculation == nil && options?.draftModel == nil
    let includeVision = options?.languageOnly != true && (ordinary || visionDFlash || visionMTP)
    let streaming = options?.streamExperts == true
    let info = try GGUFModelInfo.inspect(
      url: url,
      includeVision: includeVision && !streaming,
      streamExperts: streaming,
      includePrediction: streaming && options?.speculation == .mtp)
    if options?.speculation == .mtp, info.mtpLayers != 1 {
      throw EstimationError.invalid("MTP requires a GGUF checkpoint with a prediction head.")
    }
    if visionDFlash,
      !["qwen35", "qwen35moe"].contains(info.architecture) || info.projectorURL == nil
    {
      throw EstimationError.invalid(
        "Use a Qwen3.5 GGUF with a matching projector or select language_only for DFlash.")
    }
    if visionMTP, !["qwen35", "qwen35moe"].contains(info.architecture) || info.projectorURL == nil {
      throw EstimationError.invalid(
        "Use a Qwen3.5 GGUF with a matching projector or select language_only for MTP.")
    }
    guard options?.speculation != .dflash || info.architecture == "qwen35" else {
      throw EstimationError.unsupported("DFlash requires a dense Qwen3.5 target.")
    }
    guard
      options?.speculation != .dflash2
        || ["qwen4exp", "qwen35", "qwen35moe"].contains(info.architecture)
    else {
      throw EstimationError.unsupported("Select a compatible Qwen4 or Qwen3.5 family target.")
    }
    return info
  }

  private static func castBytes(_ sizes: [Int64]) throws -> Int64 {
    try sum(
      sizes.reduce(Int64(0)) { try sum($0, $1) },
      allocatorPadding(sizes, pageSize: Int64(getpagesize())))
  }

  private static func workspace(
    for info: GGUFModelInfo,
    contextLength: Int?,
    options: ChatLoadOptions?
  ) throws -> GGUFWorkspace {
    let multipleImages = options?.usesVisionMTP == true || options?.usesVisionDFlash == true
    let casts: GGUFCastWorkspace = info.casts
    let image = try imageWorkspace(
      vision: info.visionConfiguration,
      processor: info.processorConfiguration,
      contextLength: contextLength ?? (multipleImages ? info.contextLength : nil),
      multipleImages: multipleImages,
      encoderBytes: info.float32Vision ? Limits.floatBytes : Limits.halfBytes,
      embeddingBytes: casts.float32Attention ? Limits.floatBytes : Limits.halfBytes)
    log.debug("memory.gguf_inspected bytes=\(info.weightBytes, privacy: .public)")
    return try GGUFWorkspace(
      float32Attention: casts.float32Attention,
      float32Output: casts.float32Output,
      outputCasts: castBytes(casts.outputCastBufferSizes),
      layerCasts: castBytes(casts.layerCastBufferSizes),
      image: image
    ) { [rows = info.embeddingRows] tokens in
      try embeddingWorkspace(rows, tokens: tokens)
    }
  }

  public static func estimate(
    ggufAt url: URL,
    contextLength: Int?,
    options: ChatLoadOptions? = nil,
    draftBytes: Int64 = 0,
    draftMetadata: Data? = nil
  ) throws -> ChatMemoryEstimate {
    let info = try inspectGGUF(url, options: options)
    let pageSize = Int64(getpagesize())
    let padding = try allocatorPadding(info.decodedBufferSizes, pageSize: pageSize)
    let workspace = try workspace(for: info, contextLength: contextLength, options: options)
    if let options, options.streamExperts {
      if options.speculation == .mtp {
        guard options.supportsEmbeddedTextMTP, !options.turboKV, info.architecture == "qwen35moe",
          let plan = info.expertStreaming, draftBytes == 0, draftMetadata == nil
        else { throw EstimationError.invalid("Use Qwen3.5 MoE with an embedded GGUF head.") }
        let prediction = MTPSelection(
          options: options,
          context: contextLength ?? info.contextLength,
          weights: info.weightBytes,
          assistant: 0,
          padding: padding,
          gguf: workspace)
        return try prediction.estimate(target: info.configuration, draft: nil)
          .includingExperts(ExpertStorage(plan))
      }
      guard let plan = info.expertStreaming, options.supportsExpertStreaming,
        draftBytes == 0, draftMetadata == nil
      else {
        throw EstimationError.invalid("Select a supported GGUF expert model without a draft.")
      }
      let resident = try estimateOrdinary(
        metadata: info.configuration,
        modelBytes: info.weightBytes,
        contextLength: contextLength ?? info.contextLength,
        gguf: workspace,
        options: options,
        allocatorPaddingBytes: padding)
      return try resident.includingExperts(ExpertStorage(plan))
    }
    return try estimate(
      metadata: info.configuration,
      modelBytes: info.weightBytes,
      contextLength: contextLength,
      gguf: workspace,
      options: options,
      draftBytes: draftBytes,
      draftMetadata: draftMetadata,
      allocatorPaddingBytes: padding
    )
  }

  struct GGUFWorkspace {
    let float32Attention: Bool
    let float32Output: Bool
    let outputCasts: Int64
    let layerCasts: Int64
    var image: ImageWorkspace?
    let embeddingWorkspace: (Int64) throws -> Int64
  }

  struct ImageWorkspace {
    // Qwen3VLProcessor defaults to 1,280 merged tokens per image.
    static let defaultTokens: Int64 = 1_280
    let input: Int64
    let vision: Int64
    let merged: Int64

    func prefillBytes(text: Int64) throws -> Int64 {
      // The input retains the pixels. Text chunks use slices of the merged embeddings.
      try sum(input, max(vision, sum(merged, text)))
    }
  }

  private struct Vision: Decodable {
    let patchSize: Int64
    let spatialMergeSize: Int64
    let temporalPatchSize: Int64
    var inChannels: Int64?
    let hiddenSize: Int64
    let intermediateSize: Int64
    let numHeads: Int64
    let outHiddenSize: Int64
  }

  private struct Processor: Decodable {
    let maxPixels: Int64
  }

  static func imageWorkspace(
    vision: Data?,
    processor: Data?,
    contextLength: Int?,
    multipleImages: Bool = false,
    encoderBytes: Int64 = Limits.halfBytes,
    embeddingBytes: Int64 = Limits.halfBytes
  ) throws -> ImageWorkspace? {
    guard vision != nil || processor != nil else { return nil }
    guard let vision, let processor else {
      throw EstimationError.invalid("Missing GGUF image processor or vision dimensions.")
    }
    guard let contextLength, contextLength > 0 else { return nil }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let config = try decoder.decode(Vision.self, from: vision)
    // Multiple images can use the entire context across turns.
    let pixels = try decoder.decode(Processor.self, from: processor).maxPixels
    guard pixels > 0 else {
      throw EstimationError.invalid("Check the image processor pixel limit.")
    }
    let limit = Int64(contextLength)
    return try imageWorkspace(
      config: config,
      tokens: multipleImages ? limit : min(limit, ImageWorkspace.defaultTokens),
      pixels: multipleImages ? nil : pixels,
      encoderBytes: encoderBytes,
      embeddingBytes: embeddingBytes)
  }

  private static func qwenVision(_ metadata: Data) throws -> Vision? {
    struct Configuration: Decodable {
      let visionConfig: Vision?
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    guard var vision = try decoder.decode(Configuration.self, from: metadata).visionConfig else {
      return nil
    }
    // Qwen3VLConfiguration uses RGB when the checkpoint omits in_channels.
    let rgbChannels: Int64 = 3
    if vision.inChannels == nil { vision.inChannels = rgbChannels }
    return vision
  }

  static func qwenImageWorkspace(metadata: Data, tokens: Int64) throws -> ImageWorkspace {
    guard let vision = try qwenVision(metadata) else {
      throw EstimationError.invalid("Provide the Qwen vision configuration.")
    }
    return try imageWorkspace(config: vision, tokens: tokens, pixels: nil)
  }

  static func decisionPrefill(
    metadata: Data, tokens: Int64, bytes: Int64, text: Int64, singleImage: Bool = false
  ) throws -> Int64 {
    guard tokens > 0, let vision = try qwenVision(metadata) else { return text }
    let rows = singleImage ? min(tokens, ImageWorkspace.defaultTokens) : tokens
    let media = try imageWorkspace(
      config: vision, tokens: rows, pixels: nil, encoderBytes: bytes, embeddingBytes: bytes)
    // Qwen3.5 merges the image rows into the full prompt before chunking the text.
    let otherRows = try product(tokens - rows, vision.outHiddenSize, bytes)
    return try media.prefillBytes(text: sum(text, otherRows))
  }

  private static func imageWorkspace(
    config: Vision,
    tokens limit: Int64,
    pixels: Int64?,
    encoderBytes: Int64 = Limits.halfBytes,
    embeddingBytes: Int64 = Limits.halfBytes
  ) throws -> ImageWorkspace {
    guard config.patchSize > 0, config.spatialMergeSize > 0, config.numHeads > 0,
      let channels = config.inChannels, channels > 0,
      config.temporalPatchSize > 0, config.hiddenSize > 0,
      config.intermediateSize > 0, config.outHiddenSize > 0
    else {
      throw EstimationError.invalid("Check the image grid and vision encoder dimensions.")
    }
    let patch = try product(config.patchSize, config.patchSize)
    let group = try product(config.spatialMergeSize, config.spatialMergeSize)
    let tokens = pixels.map { min(limit, $0 / patch / group) } ?? limit
    let patches = try product(tokens, group)
    let input = try product(
      patches, patch, channels, config.temporalPatchSize, Int64(MemoryLayout<Float>.size))
    // The vision tower processes all patches before SwiftLM chunks the text.
    let residual = try product(patches, config.hiddenSize, encoderBytes)
    let head = config.hiddenSize / config.numHeads
    let narrow: Int64 = 64
    let medium: Int64 = 80
    let wide: Int64 = 128
    let projections: Int64 = 3
    let fused = [narrow, medium, wide].first { $0 >= head } ?? head
    let qkv = try product(projections, residual)
    let padded =
      try fused == head ? 0 : product(projections, patches, config.numHeads, fused, encoderBytes)
    let attention = try sum(qkv, padded, product(patches, config.numHeads, fused, encoderBytes))
    let feedForward = try product(patches, config.intermediateSize, encoderBytes)
    let encoder = try sum(residual, max(attention, feedForward))
    // The vision model converts the merged features to the text embedding type.
    let features = try product(tokens, config.outHiddenSize, embeddingBytes)
    return try ImageWorkspace(
      input: input, vision: max(encoder, sum(residual, features)), merged: features)
  }

  // Match MetalAllocator::malloc in the pinned mlx-swift fork. Each buffer occupies
  // whole pages above the page size and uses quarter-power-of-two steps above 32 KiB.
  static func allocatorPadding(_ sizes: [Int64], pageSize: Int64) throws -> Int64 {
    let threshold: Int64 = 32_768
    let quarter = 2
    let limit = Int128(Int64.max)
    func rounded(_ bytes: Int128, to step: Int128) -> Int128 {
      ((bytes + step - 1) / step) * step
    }
    var padding: Int128 = 0
    guard pageSize > 0 else { throw EstimationError.invalid("Invalid page size.") }
    for size in sizes where size > pageSize {
      let aligned = rounded(Int128(size), to: Int128(pageSize))
      var allocated = aligned
      if aligned > threshold {
        let exponent = Int128.bitWidth - 1 - aligned.leadingZeroBitCount
        let granularity = max(Int128(threshold), Int128(1) << (exponent - quarter))
        allocated = rounded(aligned, to: granularity)
      }
      padding += allocated - Int128(size)
      guard allocated <= limit, padding <= limit else {
        throw EstimationError.invalid("Metal buffer sizes exceed Int64.")
      }
    }
    return Int64(padding)
  }
}

// MARK: - GGUF row lookups

extension ChatMemoryEstimate {
  private static func embeddingWorkspace(_ rows: [GGUFRowWorkspace], tokens: Int64) throws -> Int64
  {
    guard tokens >= 0 else {
      throw EstimationError.invalid("Specify a nonnegative embedding token count.")
    }
    guard tokens > 0 else { return 0 }
    var peak: Int64 = 0
    var heads: Int64 = 0
    for table in rows {
      let working = try lookupBytes(table, tokens: tokens)
      if table.ngramHead {
        // Qwen4 concatenates the head results after the last lookup.
        heads = try sum(heads, castBytes([product(tokens, table.rowBytes)]))
        peak = try max(peak, sum(heads, working))
      } else {
        peak = max(peak, working)
      }
    }
    return peak
  }

  private static func lookupBytes(_ table: GGUFRowWorkspace, tokens: Int64) throws -> Int64 {
    let count = min(tokens, table.capacity)
    let packed = try product(count, table.encodedRowBytes)
    let raw = try product(count, table.rowBytes)
    let decoded = try castBytes([raw])
    let replacement = try castBytes([product(table.capacity, table.rowBytes)])
    // Normalization copies the IDs. Scatter and gather each need Swift and MLX indices.
    let idBytes = Int64(MemoryLayout<Int>.stride)
    let indexBytes = Int64(MemoryLayout<Int32>.stride)
    let ids = try product(tokens, Limits.pair, idBytes)
    let indexes = try product(count, Limits.pair, idBytes + indexBytes)
    var total = try sum(ids, indexes, packed, decoded, replacement)
    if tokens > table.capacity {
      // The lookup keeps each gather until it concatenates the results.
      let full = try product(tokens / table.capacity, replacement)
      let tail = try product(tokens % table.capacity, table.rowBytes)
      total = try sum(total, full, castBytes([tail]))
    }
    switch table.decoding {
    case .direct: return total
    case .staged: return try sum(total, raw)
    case let .affine(bits, rotated):
      let groups = try product(count, table.width / Limits.smallGroup)
      let words = try product(groups, Limits.smallGroup / Limits.bitsPerByte, bits)
      let scales = try product(groups, Limits.halfBytes)
      // Repacking stages the words twice and allocates separate scales and biases.
      let repack = try sum(words, scales, scales, words, castBytes([words, scales, scales]))
      guard rotated else { return try sum(total, repack) }
      let rotation = try castBytes([product(count, table.width, Limits.floatBytes)])
      return try sum(total, repack, rotation, rotation, decoded)
    }
  }
}
