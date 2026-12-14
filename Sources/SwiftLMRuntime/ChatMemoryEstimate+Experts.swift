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
    metadata: Data,
    modelBytes: Int64,
    contextLength: Int?,
    options: ChatLoadOptions,
    inspect: () throws -> ExpertStorage
  ) throws -> ChatMemoryEstimate {
    var target = try Model.read(metadata, options: options)
    guard target.isQwen4 else {
      throw EstimationError.unsupported("Use a Qwen4 MoE text safetensors checkpoint.")
    }
    guard let length = contextLength ?? target.maxPositionEmbeddings, length > 0 else {
      throw EstimationError.invalid("Specify a positive context length for expert streaming.")
    }
    let step = options.prefillSize ?? Limits.defaultPrefill
    guard step > 0 else { throw EstimationError.invalid("Use a positive prefill size.") }
    let experts = try inspect()
    guard options.streamExperts, options.supportsExpertStreaming,
      experts.streamedBytes > 0, experts.streamedBytes < modelBytes,
      experts.cacheLimitBytes > 0, experts.workspaceBytes > 0
    else { throw EstimationError.invalid("Check the expert layout and streaming options.") }
    let unknown = target.unknownPrecision
    // Budget FP32 activations when the checkpoint does not declare its activation precision.
    if unknown { target.dtype = "float32" }
    let bits = try target.cacheBits(options, request: nil, bounded: false, gguf: nil)
    let costs = try target.costs(
      tokens: Int64(length),
      step: Int64(step),
      bits: bits,
      bounded: false,
      dflash: nil,
      options: options)
    guard let snapshots = try costs.retainedBytes(entries: options.promptCacheEntries ?? 1) else {
      throw EstimationError.invalid("Missing Qwen4 expert prompt reservation.")
    }
    let shared = modelBytes - experts.streamedBytes
    let total = try sum(
      shared,
      experts.cacheLimitBytes,
      experts.workspaceBytes,
      costs.cache,
      snapshots.total,
      max(costs.prefill, costs.decode))
    log.debug("memory.experts_estimated bytes=\(total, privacy: .public)")
    return ChatMemoryEstimate(
      modelBytes: shared,
      allocatorPaddingBytes: nil,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: costs.cache,
      draftCacheBytes: 0,
      promptSnapshotBytes: snapshots.prompt,
      historySnapshotBytes: snapshots.history,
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
