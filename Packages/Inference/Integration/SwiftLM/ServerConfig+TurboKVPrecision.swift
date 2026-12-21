//
//  ServerConfig+TurboKVPrecision.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDServing
import MLXLMCommon

private let log = AppLogger.logger(category: "ServerConfigTurboKVPrecision")

extension ServerConfig {
  func prepareTurbo(
    parameters: inout GenerateParameters, scope: PromptCacheScope
  ) throws -> (TurboKVPrecision?, PromptCacheScope) {
    guard turboKV, parameters.kvBits == nil, ctxSize == nil || nativeMTPSnapshots else {
      return (nil, scope)
    }
    parameters.kvCache = try turboKVPrecision.configuration()
    return (turboKVPrecision, turboKVPrecision.scope(scope))
  }
}

// MARK: - TurboKVPrecision

extension TurboKVPrecision {
  func prepare(_ cache: inout [KVCache], start: Int = Self.compressionStart) {
    _ = maybeTurboQuantizeKVCache(
      cache: &cache,
      keyBits: keyBits,
      valueBits: valueBits,
      quantizedKVStart: start,
      mseEightBitKeys: keyBits == UInt8.bitWidth)
  }

  func pack(_ cache: inout [KVCache]) {
    prepare(&cache)
    for case let layer as TurboQuantKVCache in cache { layer.compressRawCache() }
  }
}
