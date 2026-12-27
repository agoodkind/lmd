//
//  ChatMemoryEstimate+Experts.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLLM
import SwiftLMCore

private let log = AppLogger.logger(category: "ExpertMemoryEstimate")

extension ChatMemoryEstimate {
  public struct ExpertStorage: Codable, Sendable, Equatable {
    public let streamedBytes: Int64
    public let cacheLimitBytes: Int64
    public let workspaceBytes: Int64

    enum CodingKeys: String, CodingKey {
      case streamedBytes = "streamed_bytes"
      case cacheLimitBytes = "cache_limit_bytes"
      case workspaceBytes = "workspace_bytes"
    }

    public init(_ plan: Qwen4ExpertReservation) {
      streamedBytes = plan.streamedBytes
      cacheLimitBytes = plan.cacheLimitBytes
      workspaceBytes = plan.workspaceBytes
    }
  }

  // Until the first memory sample, only the shared weights are certain to be resident.
  var residentExpertWeights: Int64? { expertStreaming == nil ? nil : modelBytes }

  static func expertOutputBytes(tokens: Int64, width: Int64) throws -> Int64 {
    guard tokens > Qwen4ExpertReservation.chunkTokens else { return 0 }
    // The reducer retains every completed chunk while it concatenates the output.
    return try product(tokens, width, Limits.floatBytes, Limits.pair)
  }

  // GGUF inspection already excludes the routed projections from decoded resident weights.
  func includingExperts(_ storage: ExpertStorage) throws -> Self {
    guard storage.streamedBytes > 0, storage.cacheLimitBytes > 0, storage.workspaceBytes > 0 else {
      throw EstimationError.invalid("Check the expert storage sizes.")
    }
    var result = self
    result.expertStreaming = storage
    result.totalBytes = try Self.sum(totalBytes, storage.cacheLimitBytes, storage.workspaceBytes)
    return result
  }

  public static func estimateStreaming(
    model: ModelDescriptor, metadata: Data, contextLength: Int?, options: ChatLoadOptions
  ) throws -> ChatMemoryEstimate {
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    if options.speculation == .mtp {
      return try streamedMTP(
        model: model, metadata: metadata, contextLength: contextLength, options: options)
    }
    if convertedText(metadata) == .deepSeek {
      guard options.streamExperts, options.supportsExpertStreaming, (options.parallel ?? 1) == 1
      else {
        throw EstimationError.invalid(
          "Use one native MLX text slot for DeepSeek V4 expert streaming.")
      }
      let storage = try Qwen4ExpertStreaming.inspectDeepSeekV4(
        directory: directory, metadata: metadata)
      let resident = model.sizeBytes - storage.reservation.streamedBytes
      guard resident > 0 else {
        throw EstimationError.invalid("Check the DeepSeek V4 resident and streamed weight sizes.")
      }
      let payload = try storage.residentSizes.reduce(0) { try sum($0, $1) }
      let padding = try allocatorPadding(storage.residentSizes, pageSize: Int64(getpagesize()))
      return try estimateIndexedText(
        DeepSeekV4(metadata, floatWeights: storage.float32),
        modelBytes: resident,
        context: contextLength,
        options: options,
        padding: max(0, sum(payload, padding) - resident),
        experts: ExpertStorage(storage.reservation))
    }
    return try streamedEstimate(
      metadata: metadata,
      modelBytes: model.sizeBytes,
      contextLength: contextLength,
      options: options
    ) { target in
      if qwen35MoESafetensors(target) {
        let storage = try Qwen4ExpertStreaming.inspectQwen35MoE(
          directory: directory,
          metadata: metadata)
        return try checkedStreamingWeights(
          storage.reservation,
          residentSizes: storage.residentSizes,
          modelBytes: model.sizeBytes,
          float32: storage.float32)
      }
      if isMiMoV2(metadata) {
        let (storage, plan) = try MiMoV2Storage.inspect(
          directory: directory,
          configuration: metadata,
          streamExperts: true)
        guard let plan else { throw EstimationError.invalid("Missing the MiMo V2 expert layout.") }
        return try checkedStreamingWeights(
          plan,
          residentSizes: storage.residentSizes,
          modelBytes: model.sizeBytes,
          float32: storage.requiresFloat32)
      }
      return try StreamingWeights(
        experts: ExpertStorage(Qwen4ExpertStreaming.inspect(directory: directory)),
        padding: options.usesVisionExperts ? visionWeightPadding(model: model) : nil,
        float32: false)
    }
  }

  public static func estimateStreaming(
    metadata: Data,
    modelBytes: Int64,
    contextLength: Int?,
    options: ChatLoadOptions,
    inspect: () throws -> ExpertStorage
  ) throws -> ChatMemoryEstimate {
    try streamedEstimate(
      metadata: metadata, modelBytes: modelBytes, contextLength: contextLength, options: options
    ) { _ in StreamingWeights(experts: try inspect(), padding: nil, float32: false) }
  }

  private static func streamedMTP(
    model: ModelDescriptor, metadata: Data, contextLength: Int?, options: ChatLoadOptions
  ) throws -> ChatMemoryEstimate {
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    guard options.streamExperts, options.supportsEmbeddedTextMTP,
      try decoder.decode(Discriminator.self, from: metadata).modelType == "qwen3_5_moe"
    else {
      throw EstimationError.invalid("Use Qwen3.5 MoE text with an embedded prediction head.")
    }
    let storage = try Qwen4ExpertStreaming.inspectQwen35MoE(
      directory: directory, metadata: metadata)
    let weights = try checkedStreamingWeights(
      storage.reservation,
      residentSizes: storage.residentSizes,
      modelBytes: model.sizeBytes,
      float32: storage.float32)
    let prediction = MTPSelection(
      options: options,
      context: contextLength,
      weights: model.sizeBytes - weights.experts.streamedBytes,
      assistant: 0,
      padding: weights.padding,
      gguf: nil)
    let data = try weights.float32 ? streamedFloat32Metadata(metadata) : metadata
    return try prediction.estimate(target: data, draft: nil).includingExperts(weights.experts)
  }

  private struct StreamingWeights {
    let experts: ExpertStorage
    let padding: Int64?
    let float32: Bool

    func ordinary(_ metadata: Data, bytes: Int64, length: Int, options: ChatLoadOptions) throws
      -> ChatMemoryEstimate
    {
      try estimateOrdinary(
        metadata: float32 ? streamedFloat32Metadata(metadata) : metadata,
        modelBytes: bytes - experts.streamedBytes,
        contextLength: length,
        gguf: nil,
        options: options,
        allocatorPaddingBytes: padding,
        vision: options.usesVisionExperts
      ).includingExperts(experts)
    }
  }

  private static func checkedStreamingWeights(
    _ plan: Qwen4ExpertReservation, residentSizes: [Int64], modelBytes: Int64, float32: Bool
  ) throws -> StreamingWeights {
    guard plan.streamedBytes > 0, plan.streamedBytes < modelBytes else {
      throw EstimationError.invalid("Check the routed and resident weight sizes.")
    }
    let payload = try residentSizes.reduce(0) { try sum($0, $1) }
    let padding = try allocatorPadding(residentSizes, pageSize: Int64(getpagesize()))
    let shared = modelBytes - plan.streamedBytes
    let extra = max(0, try sum(payload, padding) - shared)
    return StreamingWeights(experts: ExpertStorage(plan), padding: extra, float32: float32)
  }

  private static func qwen35MoESafetensors(_ target: Model) -> Bool {
    ["qwen3_5_moe", "qwen3_5_moe_text"].contains(target.modelType)
      || (target.modelType == "qwen3_5_text" && (target.numExperts ?? 0) > 0)
  }

  private static func validateStreamingFamily(
    _ target: Model, isMiMo: Bool, options: ChatLoadOptions
  ) throws {
    let qwen35 = qwen35MoESafetensors(target)
    guard target.isQwen4 || qwen35 || isMiMo else {
      throw EstimationError.unsupported(
        "Use Qwen4 MoE, Qwen3.5 MoE or converted MiMo V2 text safetensors.")
    }
    if qwen35 {
      guard (target.numExperts ?? 0) > 0, options.adapter == nil,
        options.kvBits == nil, options.kvFormat != .nvfp4,
        options.activeKVDiskMB == nil, options.recurrentSnapshot != .int8
      else {
        throw EstimationError.invalid("Use native, BF16 or INT8 attention with Qwen3.5 MoE.")
      }
    }
  }

  private static func streamedEstimate(
    metadata: Data,
    modelBytes: Int64,
    contextLength: Int?,
    options: ChatLoadOptions,
    inspect: (Model) throws -> StreamingWeights
  ) throws -> ChatMemoryEstimate {
    var mimo = try isMiMoV2(metadata) ? MiMoV2(metadata, streaming: true) : nil
    var target = try mimo?.model ?? Model.read(metadata, options: options)
    try validateStreamingFamily(target, isMiMo: mimo != nil, options: options)
    guard let length = contextLength ?? target.maxPositionEmbeddings, length > 0 else {
      throw EstimationError.invalid("Specify a positive context length for expert streaming.")
    }
    let step = options.prefillSize ?? Limits.defaultPrefill
    guard step > 0 else { throw EstimationError.invalid("Use a positive prefill size.") }
    try mimo?.validate(options, context: length, kvBits: nil)
    let storage = try inspect(target)
    let experts = storage.experts
    let padding = storage.padding
    try mimo?.accountForStorage(float32: storage.float32)
    guard options.streamExperts, options.supportsExpertStreaming,
      experts.streamedBytes > 0, experts.streamedBytes < modelBytes,
      experts.cacheLimitBytes > 0, experts.workspaceBytes > 0
    else { throw EstimationError.invalid("Check the expert layout and streaming options.") }
    if (options.parallel ?? 1) > 1 || options.usesVisionExperts {
      return try storage.ordinary(metadata, bytes: modelBytes, length: length, options: options)
    }
    let unknown = target.unknownPrecision
    // Budget FP32 activations when the checkpoint does not declare its activation precision.
    if unknown || storage.float32 { target.dtype = "float32" }
    let bits = try target.cacheBits(options, request: nil, bounded: false, gguf: nil)
    let costs =
      try mimo?.costs(
        tokens: Int64(length), step: Int64(step), bits: bits, bounded: true, promptCaching: true)
      ?? target.costs(
        tokens: Int64(length),
        step: Int64(step),
        bits: bits,
        bounded: qwen35MoESafetensors(target),
        dflash: nil,
        options: options)
    let snapshots = try costs.retainedBytes(entries: options.promptCacheEntries ?? 1)
    if snapshots == nil, mimo == nil {
      throw EstimationError.invalid("Missing expert prompt reservation.")
    }
    let shared = modelBytes - experts.streamedBytes
    let resident = try sum(shared, padding ?? 0, experts.cacheLimitBytes, experts.workspaceBytes)
    let peak = max(costs.prefill, costs.decode)
    let total = try sum(resident, costs.cache, snapshots?.total ?? 0, peak)
    log.debug("memory.experts_estimated bytes=\(total, privacy: .public)")
    return ChatMemoryEstimate(
      modelBytes: shared,
      allocatorPaddingBytes: padding,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: costs.cache,
      draftCacheBytes: 0,
      promptSnapshotBytes: snapshots?.prompt,
      historySnapshotBytes: snapshots?.history,
      prefillBytes: costs.prefill,
      decodeBytes: costs.decode,
      totalBytes: total,
      parallel: 1,
      contextLength: length,
      kvBits: bits,
      isLowerBound: unknown,
      expertStreaming: experts)
  }
}
