//
//  ModelLoadRequest+Cache.swift
//  SwiftLMControl
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore
import SwiftLMRuntime

private let log = AppLogger.logger(category: "CacheLoadOptions")

extension ModelLoadRequest {
  func validatePromptCacheQuota(
    _ options: ChatLoadOptions, for target: ModelDescriptor, maximumMiB: Int
  ) throws {
    guard let quota = options.promptCacheDiskMB else { return }
    guard (0...maximumMiB).contains(quota) else {
      throw BrokerError(kind: .invalidRequest, message: "prompt_cache_disk_mb is out of range")
    }
    guard quota > 0 else { return }
    if options.speculation == .mtp {
      try validateNativeMTPSnapshots(options, for: target)
    } else if options.speculation == .dflash {
      throw BrokerError(
        kind: .invalidRequest, message: "Disable disk caching for this speculation mode.")
    }
  }

  func validateNativeMTPSnapshots(_ options: ChatLoadOptions, for target: ModelDescriptor) throws {
    let unsupported = BrokerError(
      kind: .invalidRequest,
      message: "Use disk MTP snapshots with uncapped MLX text and a local full-attention "
        + "Qwen3.5 checkpoint with one embedded prediction layer.")
    guard options.draftModel == nil, !options.preemption,
      !options.usesVisionMTP, !target.capabilities.audio,
      contextLength == nil, options.kvFormat != .nvfp4, options.kvBits == nil,
      (options.prefillBackend ?? .mlx) == .mlx, options.adapter == nil,
      options.adapterDigest == nil,
      options.activeKVDiskMB == nil, options.prefillSize != 1,
      (options.stateFormat ?? .fp32) == .fp32, (options.recurrentSnapshot ?? .exact) == .exact
    else { throw unsupported }

    let eligible: Bool
    do {
      eligible = try ChatMemoryEstimate.supportsNativeMTPSnapshots(
        for: target, streamExperts: options.streamExperts)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.debug("mtp.snapshot_model_invalid error=\(error.localizedDescription, privacy: .public)")
      throw unsupported
    }
    guard eligible else { throw unsupported }
  }

  func visionOptions(for target: ModelDescriptor) throws -> ChatLoadOptions? {
    guard var chat else { return nil }
    try chat.resolveMTPVision(for: target, hasSafetensors: ModelCatalog.hasSafetensors)
    do {
      try chat.resolveExpertVision(for: target, compatible: ChatMemoryEstimate.supportsExpertVision)
    } catch {
      throw BrokerError(
        kind: .invalidRequest, message: "Cannot inspect the expert streaming target. \(error)")
    }
    do {
      try chat.resolveDFlashVision(for: target, compatible: ChatMemoryEstimate.supportsDFlashVision)
    } catch {
      throw BrokerError(
        kind: .invalidRequest, message: "Cannot inspect the DFlash vision target. \(error)")
    }
    return chat
  }

  private func requestedDraft(for target: ModelDescriptor, options: ChatLoadOptions) throws
    -> String?
  {
    guard options.speculation == .dflash2, options.draftModel == nil else {
      return options.draftModel
    }
    do {
      return try ChatMemoryEstimate.defaultDFlash2Draft(for: target)
    } catch {
      throw BrokerError(
        kind: .invalidRequest, message: "Cannot select the DFlash2 draft. \(error)")
    }
  }

  func selectDraft(
    for target: ModelDescriptor,
    options: ChatLoadOptions,
    resolve: (String) -> ModelDescriptor?,
    candidates: (() -> [ModelDescriptor])?,
    ggufConfiguration: ((ModelDescriptor) throws -> Data)? = nil
  ) throws -> ModelDescriptor? {
    func separate(_ model: ModelDescriptor) -> Bool {
      guard model.kind == .chat, model.id != target.id,
        model.sizeBytes > 0, model.sizeBytes <= Int64.max - target.sizeBytes
      else { return false }
      let targetURL = URL(fileURLWithPath: target.path).resolvingSymlinksInPath()
      let draftURL = URL(fileURLWithPath: model.path).resolvingSymlinksInPath()
      return draftURL.path != targetURL.path
    }
    if let id = try requestedDraft(for: target, options: options) {
      guard let draft = resolve(id) else {
        throw BrokerError(kind: .modelNotFound, message: "unknown draft model \(id)")
      }
      guard separate(draft) else {
        throw BrokerError(kind: .invalidRequest, message: "select a separate chat draft model")
      }
      try validateDraft(
        draft, for: target, options: options, ggufConfiguration: ggufConfiguration)
      return draft
    }
    guard options.speculation == .dflash else { return nil }
    guard let candidates else {
      throw BrokerError(
        kind: .invalidRequest, message: "Select a local DFlash draft with --draft-model.")
    }
    let drafts: [ModelDescriptor]
    do {
      drafts = try ChatMemoryEstimate.compatibleDFlashDrafts(
        for: target, contextLength: contextLength, candidates: candidates().filter(separate))
    } catch {
      throw BrokerError(
        kind: .invalidRequest, message: "Cannot inspect the DFlash target. \(error)")
    }
    guard let draft = drafts.first else {
      throw BrokerError(
        kind: .modelNotFound,
        message: "Install a compatible Qwen3.5 DFlash draft or select one with --draft-model.")
    }
    guard drafts.count == 1 else {
      throw BrokerError(
        kind: .invalidRequest,
        message: "Several local DFlash drafts match. Select one with --draft-model.")
    }
    return draft
  }

  private func validateDraft(
    _ draft: ModelDescriptor,
    for target: ModelDescriptor,
    options: ChatLoadOptions,
    ggufConfiguration: ((ModelDescriptor) throws -> Data)?
  ) throws {
    let snapshots = (options.promptCacheDiskMB ?? 0) > 0 && options.prefillBackend != .specPrefill
    if snapshots || options.usesCompressedDraftTarget,
      options.speculation == nil || options.speculation == .standard
    {
      try validateStandardDraftSnapshots(draft, for: target, options: options)
    }
    if options.usesDFlash, !ModelCatalog.hasDFlashWeights(in: draft.path) {
      throw BrokerError(
        kind: .invalidRequest,
        message: "DFlash needs readable weights.safetensors or model.safetensors.")
    }
    guard options.speculation == .dflash2 else { return }
    if !target.path.lowercased().hasSuffix(".gguf") {
      if options.languageOnly {
        do {
          try ModelCatalog.validateExplicitNativeDFlash2(draft, for: target)
        } catch is CancellationError {
          throw CancellationError()
        } catch {
          throw BrokerError(
            kind: .invalidRequest, message: "Check the explicit native DFlash2 draft. \(error)")
        }
      }
      return
    }
    do {
      try ModelCatalog.validateDFlash2Mask(
        in: draft.path, for: target, configuration: ggufConfiguration?(target))
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      throw BrokerError(
        kind: .invalidRequest, message: "Check the GGUF target and DFlash2 mask. \(error)")
    }
  }

  private func validateStandardDraftSnapshots(
    _ draft: ModelDescriptor, for target: ModelDescriptor, options: ChatLoadOptions
  ) throws {
    let unsupported = BrokerError(
      kind: .invalidRequest,
      message: "Use two local Qwen2 text checkpoints without preemption for draft snapshots.")
    guard contextLength == nil, !options.preemption,
      (!options.turboKV && options.kvBits == nil) || options.usesCompressedDraftTarget,
      !options.streamExperts,
      options.kvFormat == nil || options.usesPairedStoredDraftSnapshots,
      options.adapter == nil, options.activeKVDiskMB == nil,
      (options.prefillBackend ?? .mlx) == .mlx, (options.stateFormat ?? .fp32) == .fp32,
      (options.recurrentSnapshot ?? .exact) == .exact
    else { throw unsupported }
    do {
      guard try Self.isNativeQwen2Text(target), try Self.isNativeQwen2Text(draft) else {
        throw unsupported
      }
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.debug(
        "draft.snapshot_model_invalid error=\(error.localizedDescription, privacy: .public)")
      throw unsupported
    }
  }

  private static func isNativeQwen2Text(_ model: ModelDescriptor) throws -> Bool {
    guard !model.capabilities.vision, !model.capabilities.video, !model.capabilities.audio,
      !model.path.lowercased().hasSuffix(".gguf")
    else { return false }
    let url = URL(fileURLWithPath: model.path, isDirectory: true)
      .appending(component: "config.json")
    struct Declaration: Decodable {
      private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
      }

      let isNativeQwen2Text: Bool

      init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: CodingKeys.self)
        let family = try fields.decode(String.self, forKey: .modelType)
        isNativeQwen2Text = family == "qwen2" && !fields.contains(.textConfig)
      }
    }
    let data = try Data(contentsOf: url)
    return try JSONDecoder().decode(Declaration.self, from: data).isNativeQwen2Text
  }

  func validateCache(_ options: ChatLoadOptions, for target: ModelDescriptor) throws {
    if options.usesVisionDFlash {
      guard options.supportsVisionDFlash else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Use one MLX vision slot with native KV, FP32 state and one prompt entry. "
            + "Disable snapshots and preemption or select language_only.")
      }
    } else if options.speculation == .dflash {
      guard options.promptCacheEntries == nil, options.stateFormat != .bf16 else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Use DFlash without BF16 state or prompt cache entries.")
      }
    }
    if let quota = options.activeKVDiskMB {
      try validateActiveStorage(quota, options: options, target: target)
    }
    if target.capabilities.vision, !options.languageOnly, options.speculation == nil,
      options.turboKV || options.kvBits != nil || options.kvFormat != nil
    {
      try validateVisionCompression(options, target: target)
      return
    }
    try validateRecurrentOptions(options, for: target)
    try validateAttentionOptions(options, for: target)
  }

  private func validateVisionCompression(_ options: ChatLoadOptions, target: ModelDescriptor) throws
  {
    let formats = [options.kvBits != nil, options.turboKV, options.kvFormat != nil]
    guard formats.count(where: { $0 }) == 1, options.kvFormat != .nvfp4,
      contextLength == nil, !options.streamExperts, !options.preemption, options.draftModel == nil,
      options.activeKVDiskMB == nil, options.stateFormat == nil, options.recurrentSnapshot == nil,
      (options.prefillBackend ?? .mlx) == .mlx,
      try ChatMemoryEstimate.supportsCompressedVision(target)
    else {
      throw BrokerError(
        kind: .invalidRequest,
        message: "Use one cache format on an uncapped Qwen2.5-VL or Qwen3-VL checkpoint.")
    }
  }

  private func validateActiveStorage(
    _ quota: Int, options: ChatLoadOptions, target: ModelDescriptor
  ) throws {
    let bytesPerMiB = 1_048_576
    guard quota > 0, quota <= Int.max / bytesPerMiB else {
      throw BrokerError(
        kind: .invalidRequest, message: "Set active_kv_disk_mb to a positive size in MiB.")
    }
    guard !options.preemption, !options.streamExperts,
      options.speculation == nil || options.speculation == .standard,
      options.prefillBackend == nil || options.prefillBackend == .mlx,
      !target.capabilities.vision || options.languageOnly
    else {
      throw BrokerError(
        kind: .invalidRequest, message: "Use MLX text or a standard draft for disk attention.")
    }
    guard !options.turboKV, options.kvBits == nil, options.kvFormat == nil,
      options.recurrentSnapshot == nil, options.stateFormat == nil,
      (options.promptCacheDiskMB ?? 0) == 0, options.promptCacheEntries == nil
    else {
      throw BrokerError(
        kind: .invalidRequest,
        message: "Omit prompt snapshots and compression when using active disk storage.")
    }
  }

  private func validateRecurrentOptions(_ options: ChatLoadOptions, for target: ModelDescriptor)
    throws
  {
    if options.stateFormat == .bf16 {
      guard options.prefillBackend == nil || options.prefillBackend == .mlx,
        options.draftModel == nil || options.speculation == .dflash2
      else {
        throw BrokerError(
          kind: .invalidRequest, message: "Use BF16 state with MLX and omit separate drafts.")
      }
    }
    if options.kvFormat != nil {
      let embedded = options.supportsEmbeddedTextMTP && !target.path.lowercased().hasSuffix(".gguf")
      let pairedSnapshots = options.usesPairedStoredDraftSnapshots || embedded
      guard options.kvBits == nil, !options.turboKV, !options.preemption,
        options.speculation == nil || options.speculation == .dflash2 || pairedSnapshots,
        options.draftModel == nil || options.speculation == .dflash2 || pairedSnapshots,
        options.prefillBackend == nil || options.prefillBackend == .mlx,
        !target.capabilities.vision || options.languageOnly
          || options.speculation == .dflash2
      else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Use MLX text, Qwen4 DFlash2, embedded Qwen MTP or paired Qwen2 snapshots.")
      }
    }
    if options.recurrentSnapshot == .int8 {
      guard (options.promptCacheDiskMB ?? 0) > 0, !options.turboKV, options.kvBits == nil else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Select a disk quota and omit affine or TurboQuant for INT8 snapshots.")
      }
    }
  }

  private func validateAttentionOptions(_ options: ChatLoadOptions, for target: ModelDescriptor)
    throws
  {
    if options.turboKV == true {
      let embedded = options.supportsEmbeddedTextMTP && !target.path.lowercased().hasSuffix(".gguf")
      let paired = options.usesCompressedDraftTarget
      guard options.speculation == nil || embedded || paired, options.draftModel == nil || paired,
        contextLength == nil,
        !options.usesCoreMLPrefill, !target.capabilities.vision || options.languageOnly
      else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Use uncapped MLX text generation or embedded Qwen MTP with TurboQuant.")
      }
    }
    guard options.kvBits != nil else { return }
    log.debug("cache.validating_affine")
    guard !target.capabilities.vision || options.languageOnly else {
      throw BrokerError(
        kind: .invalidRequest, message: "Select language_only for an affine text cache.")
    }
    guard contextLength == nil, !options.turboKV, !options.preemption, !options.streamExperts,
      (options.speculation == nil && options.draftModel == nil)
        || options.usesCompressedDraftTarget,
      options.prefillBackend == nil || options.prefillBackend == .mlx
    else {
      throw BrokerError(
        kind: .invalidRequest,
        message: "Use kv_bits with uncapped MLX text generation without recurrent snapshots.")
    }
  }
}
