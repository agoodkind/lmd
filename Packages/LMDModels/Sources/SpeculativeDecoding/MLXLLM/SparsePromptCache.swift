//
//  SparsePromptCache.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

public protocol SparsePromptCache: KVCache {
  func preparePrompt(
    _ input: LMInput,
    model: any LLMModel,
    cache: [KVCache],
    state: LMOutput.State?,
    prefill: PrefillParameters
  ) throws -> PrepareResult
}

public func validateSparsePromptCache(_ parameters: GenerateParameters, qwen: Qwen35TextModel?)
  throws
{
  guard qwen?.model.expertStreaming == nil else {
    throw KVCacheError(
      message: "Choose a resident Qwen2, Qwen3, Qwen3.5, Qwen3.8 or Llama text target."
    )
  }
  guard try parameters.kvCachePlan() == .disabled else {
    throw KVCacheError(message: "Use SpecPrefill without cache compression or a rotating window.")
  }
}
