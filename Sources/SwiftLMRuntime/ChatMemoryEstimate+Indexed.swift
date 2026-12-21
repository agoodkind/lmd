//
//  ChatMemoryEstimate+Indexed.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "IndexedTextMemory")

extension ChatMemoryEstimate {
  protocol IndexedMedia {
    func workspace(tokens: Int64, video: Bool) throws -> Int64
    func pixelBytes(tokens: Int64) throws -> Int64
  }

  static func defaultIndexedVideo(_ model: ModelDescriptor) throws -> Self? {
    guard model.capabilities.video, !model.path.lowercased().hasSuffix(".gguf") else { return nil }
    let path = URL(fileURLWithPath: model.path).appendingPathComponent("config.json")
    guard FileManager.default.isReadableFile(atPath: path.path) else { return nil }
    let data = try Data(contentsOf: path)
    if model.capabilities.audio,
      let estimate = try Qwen3OmniAdmission.videoEstimate(
        configuration: data, directory: path.deletingLastPathComponent())
    {
      return estimate
    }
    switch convertedText(data) {
    case .glm:
      return try estimateGLMVision(model: model, config: .default, metadata: data, video: true)
    case .miniMaxVL:
      return try estimateMiniMaxVision(model: model, config: .default, metadata: data, video: true)
    default:
      return nil
    }
  }

  protocol IndexedText {
    var limit: Int { get }
    var vocabulary: Int { get }
    var bytes: Int64 { get }
    var uncertain: Bool { get }
    var generatedWeightBytes: Int64 { get throws }

    func cacheBytes(_ tokens: Int64, step: Int64) throws -> Int64
    func workspace(tokens: Int64, rows: Int64) throws -> Int64
  }

  static func indexedText(_ metadata: Data, floatWeights: Bool) throws -> (any IndexedText)? {
    switch convertedText(metadata) {
    case .glm, .glmText: try GLM5Next(metadata, floatWeights: floatWeights)
    case .kimiK3, .kimiK31: try KimiK3(metadata, floatWeights: floatWeights)
    case .miniMax, .miniMaxVL: try MiniMaxM3(metadata, floatWeights: floatWeights)
    case .v41, .v41Text: try DeepSeekV41(metadata, floatWeights: floatWeights)
    case .deepSeek: try DeepSeekV4(metadata, floatWeights: floatWeights)
    case .miMo, nil: nil
    }
  }

  // The residual mixer returns to the input precision after computing coefficients in FP32.
  static func hyperConnectionParameter(_ name: String) -> Bool {
    name.contains(".hc_attn_") || name.contains(".hc_ffn_")
      || name.contains(".attn_hc.") || name.contains(".ffn_hc.")
      || name.contains(".hc_attn.") || name.contains(".hc_ffn.") || name.contains(".hc_head.")
  }

  static func indexedPrecision(_ metadata: Data, floatWeights: Bool) throws
    -> (bytes: Int64, uncertain: Bool)
  {
    struct Precision: Decodable {
      let dtype: String?
      let torchDtype: String?
    }
    struct Envelope: Decodable {
      let textConfig: Precision?
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let root = try decoder.decode(Precision.self, from: metadata)
    let text = try decoder.decode(Envelope.self, from: metadata).textConfig
    let activation = text?.dtype ?? text?.torchDtype ?? root.dtype ?? root.torchDtype
    switch activation {
    case "float16", "bfloat16", "half":
      return (floatWeights ? Limits.floatBytes : Limits.halfBytes, false)
    case "float32": return (Limits.floatBytes, false)
    case nil: return (Limits.floatBytes, true)
    default: throw EstimationError.invalid("Check the text activation precision.")
    }
  }

  static func estimateIndexedText(
    _ model: any IndexedText,
    modelBytes: Int64,
    context: Int?,
    options: ChatLoadOptions?,
    padding: Int64?,
    media: (any IndexedMedia)? = nil,
    video: Bool = false,
    experts: ExpertStorage? = nil
  ) throws -> ChatMemoryEstimate {
    let step = Int64(options?.prefillSize ?? Limits.defaultPrefill)
    let slots = Int64(options?.parallel ?? 1)
    let suspended = Int64(options?.suspendedSlots ?? 0)
    let limit = model.limit
    let length = min(context ?? limit, limit)
    guard modelBytes > 0, (padding ?? 0) >= 0, length > 0, step > 0, slots > 0 else {
      throw EstimationError.invalid("Check weight sizes, context and slot counts.")
    }
    try validateIndexedText(options, allowsStreaming: experts != nil)
    let tokens = Int64(length)
    let cache = try model.cacheBytes(tokens, step: step)
    let encoding = try media?.workspace(tokens: tokens, video: video) ?? 0
    let pixels = try media?.pixelBytes(tokens: tokens) ?? 0
    // Cache appends can retain the previous tensors until Metal finishes copying them.
    let costs = try Costs(
      cache: cache,
      prefill: sum(cache, model.workspace(tokens: tokens, rows: min(tokens, step)), encoding),
      decode: sum(cache, model.workspace(tokens: tokens, rows: 1), pixels))
    let buffers = try costs.reservation(slots: slots, suspended: suspended, draft: nil)
    // A paused iterator retains its token IDs and the last vocabulary row.
    let ids = try product(tokens, Int64(MemoryLayout<Int>.stride + MemoryLayout<Int32>.stride))
    let logits = try product(Int64(model.vocabulary), Limits.floatBytes)
    // All slots use the same generated weights. The checkpoint size excludes them.
    let retained = try sum(model.generatedWeightBytes, product(suspended, sum(ids, logits, pixels)))
    let prefill = try sum(buffers.prefill, retained)
    let decode = try sum(buffers.decode, retained)
    let total = try sum(modelBytes, padding ?? 0, buffers.total, retained)
    log.debug("indexed.estimated bytes=\(total, privacy: .public)")
    let estimate = ChatMemoryEstimate(
      modelBytes: modelBytes,
      allocatorPaddingBytes: padding,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: buffers.target,
      draftCacheBytes: 0,
      promptSnapshotBytes: nil,
      historySnapshotBytes: nil,
      prefillBytes: prefill,
      decodeBytes: decode,
      totalBytes: total,
      parallel: Int(slots),
      contextLength: length,
      kvBits: Int(model.bytes * Limits.bitsPerByte),
      isLowerBound: model.uncertain)
    if let experts { return try estimate.includingExperts(experts) }
    return estimate
  }

  private static func validateIndexedText(_ options: ChatLoadOptions?, allowsStreaming: Bool) throws
  {
    guard let options else { return }
    guard options.kvFormat == nil, options.kvBits == nil, !options.turboKV,
      options.stateFormat != .bf16, options.recurrentSnapshot != .int8,
      options.activeKVDiskMB == nil, (options.promptCacheDiskMB ?? 0) == 0,
      (options.promptCacheEntries ?? 1) == 1
    else {
      throw EstimationError.invalid("Use native indexed caches without prompt snapshots.")
    }
    guard options.speculation == nil, options.draftModel == nil,
      !options.streamExperts || allowsStreaming,
      options.cluster == nil, options.prefillBackend == nil || options.prefillBackend == .mlx
    else {
      throw EstimationError.invalid("Use ordinary MLX text decoding with indexed caches.")
    }
  }
}

// MARK: - ChatMemoryEstimate.IndexedText

extension ChatMemoryEstimate.IndexedText {
  var generatedWeightBytes: Int64 { 0 }
}
