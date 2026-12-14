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
    if options.recurrentSnapshot == .int8 {
      guard (options.promptCacheDiskMB ?? 0) > 0, !options.turboKV, options.kvBits == nil else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Use INT8 snapshots with a positive disk quota and uncompressed attention.")
      }
    }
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
