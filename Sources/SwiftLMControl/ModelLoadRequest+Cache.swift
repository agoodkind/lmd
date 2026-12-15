//
//  ModelLoadRequest+Cache.swift
//  SwiftLMControl
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import SwiftLMCore

private let log = AppLogger.logger(category: "CacheLoadOptions")

extension ModelLoadRequest {
  func validateCache(_ options: ChatLoadOptions, for target: ModelDescriptor) throws {
    if options.speculation == .dflash {
      guard options.draftModel != nil, !options.preemption, options.promptCacheEntries == nil else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "DFlash requires draft_model without preemption or prompt cache entries.")
      }
    }
    if let quota = options.activeKVDiskMB {
      try validateActiveStorage(quota, options: options, target: target)
    }
    try validateRecurrentOptions(options, for: target)
    try validateAttentionOptions(options, for: target)
  }

  private func validateActiveStorage(
    _ quota: Int, options: ChatLoadOptions, target: ModelDescriptor
  ) throws {
    let bytesPerMiB = 1_048_576
    guard quota > 0, quota <= Int.max / bytesPerMiB else {
      throw BrokerError(
        kind: .invalidRequest, message: "Set active_kv_disk_mb to a positive size in MiB.")
    }
    guard (options.parallel ?? 1) == 1, !options.preemption, !options.streamExperts,
      options.speculation == nil, options.draftModel == nil,
      options.prefillBackend == nil || options.prefillBackend == .mlx,
      !target.capabilities.vision || options.languageOnly
    else {
      throw BrokerError(
        kind: .invalidRequest, message: "Use active disk storage with one ordinary MLX text slot.")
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
      guard options.kvBits == nil, !options.turboKV, !options.preemption,
        options.speculation == nil || options.speculation == .dflash2,
        options.draftModel == nil || options.speculation == .dflash2,
        options.prefillBackend == nil || options.prefillBackend == .mlx,
        !target.capabilities.vision || options.languageOnly || options.streamExperts
          || options.speculation == .dflash2
      else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Select one attention format with MLX text decoding or Qwen4 DFlash2.")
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
      guard options.speculation == nil, options.draftModel == nil, contextLength == nil,
        options.prefillBackend != .coreML, !target.capabilities.vision || options.languageOnly
      else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Use TurboQuant with MLX text generation, without speculation or a context cap.")
      }
    }
    guard options.kvBits != nil else { return }
    log.debug("cache.validating_affine")
    guard !target.capabilities.vision || options.languageOnly else {
      throw BrokerError(
        kind: .invalidRequest, message: "Select language_only for an affine text cache.")
    }
    guard contextLength == nil, !options.turboKV, !options.preemption, !options.streamExperts,
      options.speculation == nil, options.draftModel == nil,
      options.prefillBackend == nil || options.prefillBackend == .mlx
    else {
      throw BrokerError(
        kind: .invalidRequest,
        message: "Use kv_bits with uncapped MLX text generation without recurrent snapshots.")
    }
  }
}
