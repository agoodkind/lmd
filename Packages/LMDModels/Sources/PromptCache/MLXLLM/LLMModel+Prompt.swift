//
//  LLMModel+Prompt.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

extension LLMModel {
  func preparePrompt(
    _ input: LMInput,
    cache: [KVCache],
    state: LMOutput.State?,
    prefill: PrefillParameters
  ) throws -> PrepareResult {
    let active = (cache.first as? any ActiveAttentionLayer)?.store
    try ActiveAttentionCache.validate(cache, storeID: active?.id, model: self)
    if active != nil {
      guard input.image == nil, input.audio == nil, input.video == nil, input.text.mask == nil,
        input.text.tokens.ndim == 1, input.text.tokens.size > 0
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Provide one unpadded text sequence for active SSD attention."
        )
      }
    }
    try GGUFRowEmbedding.validatePrompt(input.text.tokens, model: self, prefill: prefill)
    // Qwen3.5 can start with a recurrent layer.
    if let sparse = cache.first(where: { $0 is any SparsePromptCache }) as? any SparsePromptCache {
      return try sparse.preparePrompt(
        input,
        model: self,
        cache: cache,
        state: state,
        prefill: prefill
      )
    }
    return try prepareAll(input.text, cache: cache, state: state, prefill: prefill, active: active)
  }

  public func prepareAll(
    _ text: LMInput.Text,
    cache: [KVCache],
    state: LMOutput.State?,
    prefill: PrefillParameters,
    active: (any ActiveAttentionStorage)? = nil
  ) throws -> PrepareResult {
    if active == nil, prefill.deferredTextChunks == nil {
      return try prepareInChunks(LMInput(text: text), cache: cache, state: state, prefill: prefill)
    }
    let step = prefill.resolvedStepSize()
    guard text.tokens.size > step else { return .tokens(text) }
    var chunks = PrefillChunks(text: text, prefill: prefill, step: step)
    if let deferred = prefill.deferredTextChunks, chunks.hasNext {
      deferred.withLock { [chunks] in $0 = chunks }
      return .tokens(text)
    }
    try withPreparedCache(cache, lengths: text.sequenceLengths) {
      var state = state
      while chunks.hasNext {
        try chunks.advanceText(text, model: self, cache: cache, state: &state, active: active)
      }
    }
    try active?.check()
    return .tokens(text[chunks.processed...])
  }
}

// MARK: - PrefillChunks

extension PrefillChunks {
  init(text: LMInput.Text, prefill: PrefillParameters, step: Int) {
    self.init(
      prefill,
      total: text.tokens.size,
      reserving: prefill.chunking == .remainder ? step : 1
    )
  }

  public mutating func advanceText(
    _ text: LMInput.Text,
    model: any LanguageModel,
    cache: [KVCache],
    state: inout LMOutput.State?,
    active: (any ActiveAttentionStorage)? = nil
  ) throws {
    try advance { range in
      let output = model(text[.newAxis, range], cache: cache.isEmpty ? nil : cache, state: state)
      try active?.check()
      state = output.state
      // Finish cache writes before another request uses the model.
      eval(cache)
    }
  }
}
