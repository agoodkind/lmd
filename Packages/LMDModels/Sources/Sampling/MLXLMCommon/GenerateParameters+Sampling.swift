//
//  GenerateParameters+Sampling.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX

public protocol ServerPenaltyProcessor: LogitProcessor, SendableMetatype {
  init(repetition: Float, presence: Float, frequency: Float)
  func prepare(vocabularySize: Int) -> MLXArray
}

// MARK: - NormalizedGreedySampler

// oMLX normalizes the complete row in its original dtype. Rounding can tie nearby scores.
// Mask request-specific stop IDs after this subtraction to preserve that rounding.
struct NormalizedGreedySampler: LogitSampler {
  let suppressor: SuppressTokensProcessor?

  func sample(logits: MLXArray) -> MLXArray {
    let scores = logits - logSumExp(logits, axis: -1, keepDims: true)
    return argMax(suppressor?.process(logits: scores) ?? scores, axis: -1)
  }
}

// MARK: - GenerateParameters

extension GenerateParameters {
  var useServerSampling: Bool { serverPenalties != nil }

  func serverProcessor(_ type: any ServerPenaltyProcessor.Type) -> (any LogitProcessor)? {
    let repetition = repetitionPenalty ?? 1
    let presence = presencePenalty ?? 0
    let frequency = frequencyPenalty ?? 0
    guard repetition != 1 || presence != 0 || frequency != 0 else { return nil }
    return type.init(repetition: repetition, presence: presence, frequency: frequency)
  }

  public func mtpCache(for model: any MTPLanguageModel, cache: [KVCache]?) throws -> [KVCache] {
    try validateGreedySelection(ordinary: false)
    let layers = try cache ?? model.newCache(parameters: self)
    try ActiveAttentionCache.validate(layers, storeID: nil)
    guard layers.allSatisfy({ $0.isTrimmable || $0 is MambaCache }) else {
      throw KVCacheError(message: "MTP Speculative decoding requires trimmable KV caches.")
    }
    return layers
  }

  func validateGreedySelection(ordinary: Bool) throws {
    if normalizeGreedy, !ordinary || temperature != 0 {
      throw ModelFactoryError.invalidConfiguration(
        "Normalized greedy selection requires ordinary decoding at temperature zero."
      )
    }
  }
}
