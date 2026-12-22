//
//  SamplingRequest+Parameters.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels
import MLXLMCommon

private let log = AppLogger.logger(category: "SamplingRequestParameters")

extension SamplingRequest {
  func generationParameters(
    in config: ServerConfig,
    settings: SamplingSettings,
    suppressed: Set<Int>,
    logprobs: Int? = nil
  ) -> GenerateParameters {
    let filters = samplingFilters(in: config)
    var parameters = GenerateParameters(
      maxTokens: settings.maxTokens,
      maxKVSize: config.rotatingCapacity,
      kvBits: kvBits,
      temperature: settings.temperature,
      topP: filters.topP,
      topK: filters.topK,
      minP: filters.minP,
      repetitionPenalty: settings.repeatPenalty,
      prefillStepSize: config.prefillSize)
    parameters.recurrentState = config.stateFormat
    parameters.attentionFormat = config.attentionFormat
    parameters.suppressedTokenIDs = suppressed
    parameters.serverPenalties = ServerPenalties.self
    parameters.normalizeGreedy = normalizesGreedy
    if let logprobs { parameters.logProbabilities = logprobs }
    parameters.frequencyPenalty = frequencyPenalty.map(Float.init)
    parameters.presencePenalty = presencePenalty.map(Float.init)
    return parameters
  }
}

// MARK: - ChatCompletionRequest

extension ChatCompletionRequest {
  var requestedLogprobs: Int? {
    guard logprobs == true else { return nil }
    return topLogprobs ?? 0
  }
}
