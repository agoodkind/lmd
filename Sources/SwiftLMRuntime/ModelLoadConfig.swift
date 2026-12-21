//
//  ModelLoadConfig.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-23.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import SwiftLMCore

// MARK: - LoadPriority

/// Eviction priority tiers. A load can only preempt a busy model whose priority
/// is strictly lower, and idle eviction prefers the lowest priority first, so
/// chat and video models keep their memory while embedding models yield it.
public enum LoadPriority {
  /// Default for chat and video models: kept resident under contention.
  public static let high = 100
  /// Default for embedding models: the first to be evicted or preempted.
  public static let low = 10

  /// The default priority for a model of `kind` when none is set explicitly.
  public static func kindDefault(for kind: ModelKind) -> Int {
    kind == .embedding ? low : high
  }
}

// MARK: - ModelLoadConfig

public struct ModelLoadConfig: Codable, Sendable, Equatable {
  public let identifier: String?
  public let contextLength: Int?
  public let evalBatchSize: Int?
  public let flashAttention: Bool?
  public let offloadKVCacheToGPU: Bool?
  public let gpu: String?
  public let ttlSeconds: Int?
  /// Explicit eviction priority override. When nil, the kind default applies.
  public let priority: Int?
  /// When true, the model is never auto-unloaded, evicted, or preempted.
  public let pinned: Bool
  public let ignoredFields: [String]
  public internal(set) var chat: ChatLoadOptions?
  public internal(set) var adapterBytes: Int64?
  public let draftBytes: Int64?
  public var memoryEstimate: ChatMemoryEstimate?

  public init(
    identifier: String? = nil,
    contextLength: Int? = nil,
    evalBatchSize: Int? = nil,
    flashAttention: Bool? = nil,
    offloadKVCacheToGPU: Bool? = nil,
    gpu: String? = nil,
    ttlSeconds: Int? = nil,
    priority: Int? = nil,
    pinned: Bool = false,
    ignoredFields: [String] = [],
    chat: ChatLoadOptions? = nil,
    draftBytes: Int64? = nil,
    adapterBytes: Int64? = nil,
    memoryEstimate: ChatMemoryEstimate? = nil
  ) {
    self.identifier = Self.normalizedString(identifier)
    self.contextLength = Self.positiveInt(contextLength)
    self.evalBatchSize = Self.positiveInt(evalBatchSize)
    self.flashAttention = flashAttention
    self.offloadKVCacheToGPU = offloadKVCacheToGPU
    self.gpu = Self.normalizedString(gpu)
    self.ttlSeconds = Self.positiveInt(ttlSeconds)
    self.priority = priority
    self.pinned = pinned
    self.ignoredFields = ignoredFields.sorted()
    self.chat = chat
    self.draftBytes = draftBytes
    self.adapterBytes = adapterBytes
    self.memoryEstimate = memoryEstimate
  }

  public static let `default` = ModelLoadConfig()

  public var chatContextLength: Int? {
    if chat?.speculation == .mtp, chat?.turboKV == true { return contextLength }
    if chat?.usesCompressedDraftTarget == true { return contextLength }
    guard
      chat?.preemption == true || chat?.speculation == .mtp || chat?.usesDFlash == true
        || chat?.streamExperts == true
        || chat?.prefillBackend == .specPrefill || chat?.kvFormat != nil
        || chat?.stateFormat != nil || chat?.recurrentSnapshot != nil || chat?.activeKVDiskMB != nil
    else { return contextLength }
    return contextLength ?? memoryEstimate?.contextLength
  }

  public func reservationBytes(for model: ModelDescriptor) -> Int64 {
    memoryEstimate?.totalBytes ?? weightBytes(for: model)
  }

  public func weightBytes(for model: ModelDescriptor) -> Int64 {
    model.sizeBytes + (draftBytes ?? 0) + (adapterBytes ?? 0)
  }

  /// Resolved eviction priority for a model of `kind`, applying the explicit
  /// override when present and the kind default otherwise.
  public func effectivePriority(for kind: ModelKind) -> Int {
    priority ?? LoadPriority.kindDefault(for: kind)
  }

  /// Whether the model is pinned and therefore exempt from every eviction path.
  public var isPinned: Bool {
    pinned
  }

  public func normalized(for kind: ModelKind) -> ModelLoadConfig {
    var ignored = ignoredFields
    if evalBatchSize != nil {
      ignored.append("eval_batch_size")
    }
    if flashAttention != nil {
      ignored.append("flash_attention")
    }
    if offloadKVCacheToGPU != nil {
      ignored.append("offload_kv_cache_to_gpu")
    }
    if gpu != nil {
      ignored.append("gpu")
    }

    return ModelLoadConfig(
      identifier: identifier,
      contextLength: contextLength,
      evalBatchSize: kind == .chat ? evalBatchSize : nil,
      flashAttention: kind == .chat ? flashAttention : nil,
      offloadKVCacheToGPU: kind == .chat ? offloadKVCacheToGPU : nil,
      gpu: kind == .chat ? gpu : nil,
      ttlSeconds: ttlSeconds,
      priority: priority,
      pinned: pinned,
      ignoredFields: Array(Set(ignored)),
      chat: chat,
      draftBytes: draftBytes,
      adapterBytes: adapterBytes,
      memoryEstimate: memoryEstimate
    )
  }

  public func merged(with override: ModelLoadConfig?) -> ModelLoadConfig {
    guard let override else {
      return self
    }
    return ModelLoadConfig(
      identifier: override.identifier ?? identifier,
      contextLength: override.contextLength ?? contextLength,
      evalBatchSize: override.evalBatchSize ?? evalBatchSize,
      flashAttention: override.flashAttention ?? flashAttention,
      offloadKVCacheToGPU: override.offloadKVCacheToGPU ?? offloadKVCacheToGPU,
      gpu: override.gpu ?? gpu,
      ttlSeconds: override.ttlSeconds ?? ttlSeconds,
      priority: override.priority ?? priority,
      pinned: pinned || override.pinned,
      ignoredFields: Array(Set(ignoredFields).union(override.ignoredFields)),
      chat: override.chat ?? chat,
      draftBytes: override.chat == nil ? draftBytes : override.draftBytes,
      adapterBytes: override.chat == nil ? adapterBytes : override.adapterBytes
    )
  }

  private static func normalizedString(_ value: String?) -> String? {
    guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty
    else {
      return nil
    }
    return trimmed
  }

  private static func positiveInt(_ value: Int?) -> Int? {
    guard let value, value > 0 else {
      return nil
    }
    return value
  }

  enum CodingKeys: String, CodingKey {
    case identifier
    case contextLength = "context_length"
    case evalBatchSize = "eval_batch_size"
    case flashAttention = "flash_attention"
    case offloadKVCacheToGPU = "offload_kv_cache_to_gpu"
    case gpu
    case ttlSeconds = "ttl"
    case priority
    case pinned
    case ignoredFields = "ignored_fields"
    case chat
    case draftBytes = "draft_bytes"
    case adapterBytes = "adapter_bytes"
    case memoryEstimate = "memory_estimate"
  }
}
