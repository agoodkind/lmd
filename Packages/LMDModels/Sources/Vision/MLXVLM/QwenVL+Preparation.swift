//
//  QwenVL+Preparation.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

extension QwenVL {
  static func newCache(_ model: any KVCacheDimensionProvider, parameters: GenerateParameters?)
    throws -> [KVCache]
  {
    let start = model.kvCacheStart
    return try model.kvHeads.map { heads -> KVCache in
      if let format = parameters?.attentionFormat {
        return try format.denseLayer(heads: heads, start: start, parameters: parameters)
      }
      return try makeAttentionKVCache(parameters: parameters, start: start)
    }
  }
}
