//
//  GenerateParameters+Batching.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXLMCommon

private let log = AppLogger.logger(category: "GenerateParametersBatching")

extension GenerateParameters {
  // Batch rows use a sampler without a history processor or an active cache store.
  var supportsContinuousBatching: Bool {
    if let bits = kvBits {
      let fourBits = 4
      let eightBits = 8
      return (bits == fourBits || bits == eightBits) && maxKVSize == nil && attentionFormat == nil
        && !usesHistoryPenalty && logProbabilities == nil && kvCache == nil
        && kvScheme == nil && activeAttention == nil
    }
    return supportsDraftPrefix
      && (attentionFormat == nil || attentionFormat == .bf16
        || (attentionFormat == .int8 && maxKVSize == nil))
  }

  var supportsDraftPrefix: Bool {
    !usesHistoryPenalty && logProbabilities == nil && kvBits == nil && kvCache == nil
      && kvScheme == nil && activeAttention == nil
  }

  var usesHistoryPenalty: Bool {
    let repetition = repetitionPenalty ?? 1
    return (repetition != 0 && repetition != 1) || (frequencyPenalty ?? 0) != 0
      || (presencePenalty ?? 0) != 0
  }
}

// MARK: - ChatCompletionRequest

extension ChatCompletionRequest {
  func applyHistoryPenalties(to parameters: inout GenerateParameters) {
    parameters.frequencyPenalty = frequencyPenalty.map(Float.init)
    parameters.presencePenalty = presencePenalty.map(Float.init)
  }

  func allowsBatching(parameters: GenerateParameters) -> Bool {
    !parameters.usesHistoryPenalty && logprobs != true && activeTools?.isEmpty != false
      && (kvBits == nil || (parameters.kvBits == kvBits && parameters.supportsContinuousBatching))
  }
}

func mtpVerificationBlock(parameters: GenerateParameters, draftTokens: Int) -> Int {
  let minimum = 2
  let maximum = parameters.maxTokens.map { max(minimum, $0 - 1) } ?? Int.max
  return min(maximum, draftTokens + 1)
}
