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
      throw EstimationError.invalid("Check the GGUF expert storage sizes.")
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
    return try streamedEstimate(
      metadata: metadata,
      modelBytes: model.sizeBytes,
      contextLength: contextLength,
      options: options
    ) {
      let storage = try ExpertStorage(Qwen4ExpertStreaming.inspect(directory: directory))
      guard isMiMoV2(metadata) else { return (storage, nil) }
      // MLX reads each routed projection on demand and rounds only the resident tensors here.
      let sizes = try safetensorSizes(in: directory)
      var resident = [Int64]()
      var routed: Int64 = 0
      for (path, bytes) in sizes {
        if path.contains(".mlp.switch_mlp.") {
          routed = try sum(routed, bytes)
        } else {
          resident.append(bytes)
        }
      }
      guard routed == storage.streamedBytes, routed < model.sizeBytes, !resident.isEmpty else {
        throw EstimationError.invalid("Check the MiMo V2 routed and resident weight sizes.")
      }
      let payload = try resident.reduce(0) { try sum($0, $1) }
      let padding = try allocatorPadding(resident, pageSize: Int64(getpagesize()))
      return (storage, max(0, try sum(payload, padding) - (model.sizeBytes - routed)))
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
    ) { (try inspect(), nil) }
  }

  private static func streamedEstimate(
    metadata: Data,
    modelBytes: Int64,
    contextLength: Int?,
    options: ChatLoadOptions,
    inspect: () throws -> (ExpertStorage, Int64?)
  ) throws -> ChatMemoryEstimate {
    let mimo = try isMiMoV2(metadata) ? MiMoV2(metadata, streaming: true) : nil
    var target = try mimo?.model ?? Model.read(metadata, options: options)
    guard target.isQwen4 || mimo != nil else {
      throw EstimationError.unsupported("Use Qwen4 MoE or converted MiMo V2 text safetensors.")
    }
    guard let length = contextLength ?? target.maxPositionEmbeddings, length > 0 else {
      throw EstimationError.invalid("Specify a positive context length for expert streaming.")
    }
    let step = options.prefillSize ?? Limits.defaultPrefill
    guard step > 0 else { throw EstimationError.invalid("Use a positive prefill size.") }
    try mimo?.validate(options, context: length, kvBits: nil)
    let (experts, padding) = try inspect()
    guard options.streamExperts, options.supportsExpertStreaming,
      experts.streamedBytes > 0, experts.streamedBytes < modelBytes,
      experts.cacheLimitBytes > 0, experts.workspaceBytes > 0
    else { throw EstimationError.invalid("Check the expert layout and streaming options.") }
    let unknown = target.unknownPrecision
    // Budget FP32 activations when the checkpoint does not declare its activation precision.
    if unknown { target.dtype = "float32" }
    let bits = try target.cacheBits(options, request: nil, bounded: false, gguf: nil)
    let costs =
      try mimo?.costs(
        tokens: Int64(length), step: Int64(step), bits: bits, bounded: true, promptCaching: true)
      ?? target.costs(
        tokens: Int64(length),
        step: Int64(step),
        bits: bits,
        bounded: false,
        dflash: nil,
        options: options)
    let snapshots = try costs.retainedBytes(entries: options.promptCacheEntries ?? 1)
    if snapshots == nil, mimo == nil {
      throw EstimationError.invalid("Missing Qwen4 expert prompt reservation.")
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
