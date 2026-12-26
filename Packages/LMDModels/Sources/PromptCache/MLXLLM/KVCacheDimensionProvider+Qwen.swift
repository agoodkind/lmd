//
//  KVCacheDimensionProvider+Qwen.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

extension KVCacheDimensionProvider {
  func qwenHybridCache(
    parameters: GenerateParameters?,
    linearLayers: [Bool],
    storedStart: KVCacheStart
  ) throws -> [KVCache] {
    let cache: [KVCache] = try linearLayers.enumerated().map { index, linear in
      if linear { return MambaCache() }
      if let format = parameters?.attentionFormat {
        return try format.denseLayer(
          heads: kvHeads[index], start: storedStart, parameters: parameters)
      }
      return try makeAttentionKVCache(parameters: parameters, start: kvCacheStart)
    }
    return try (parameters?.recurrentState ?? .fp32).configureGatedDelta(cache)
  }
}
