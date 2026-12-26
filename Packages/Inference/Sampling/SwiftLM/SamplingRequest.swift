//
//  SamplingRequest.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "SamplingRequest")

protocol SamplingRequest {
  var kvBits: Int? { get set }
  var wantsStream: Bool { get }
  var wantsProgress: Bool { get }
  var ignoresEOS: Bool { get }
  var normalizesGreedy: Bool { get }
  var maxTokens: Int? { get }
  var maxCompletionTokens: Int? { get }
  var temperature: Double? { get }
  var topP: Double? { get }
  var topK: Int? { get }
  var minP: Double? { get }
  var repetitionPenalty: Double? { get }
  var frequencyPenalty: Double? { get }
  var presencePenalty: Double? { get }
  var logitBias: [String: Double]? { get }
  var stop: StopSequences? { get }
}

// MARK: - ChatCompletionRequest

extension ChatCompletionRequest: SamplingRequest {
  var wantsStream: Bool { stream == true }
  var wantsProgress: Bool { returnProgress == true }
  var ignoresEOS: Bool { ignoreEOS == true }
  var normalizesGreedy: Bool { normalizeGreedy == true }
}

// MARK: - TextCompletionRequest

extension TextCompletionRequest: SamplingRequest {
  var wantsStream: Bool { stream == true }
  var wantsProgress: Bool { returnProgress == true }
  var ignoresEOS: Bool { ignoreEOS == true }
  var normalizesGreedy: Bool { normalizeGreedy == true }

  var maxCompletionTokens: Int? { nil }
}

// MARK: - SamplingRequest

extension SamplingRequest {
  func applyingKVDefault(_ config: ServerConfig) -> Self {
    var request = self
    if request.kvBits == nil { request.kvBits = config.kvBits }
    return request
  }

  func validateAttentionFormat(_ config: ServerConfig) throws {
    if config.attentionFormat != nil, kvBits != nil {
      throw ChatConstraint.invalid(
        .kvBits, "Omit kv_bits when the model has an explicit attention format.")
    }
  }

  private func reject(_ key: ChatCompletionRequest.CodingKeys, _ message: String) -> DecodingError {
    ChatConstraint.invalid(key, message)
  }

  func validateSampling(generation: Bool = true) throws {
    if wantsProgress, !wantsStream || !generation {
      throw reject(.returnProgress, "Use return_progress only for streaming generation.")
    }
    if let maxTokens, maxTokens < 1 {
      throw reject(.maxTokens, "Use a positive max_tokens value.")
    }
    try validateProbabilities()
    try validatePenalties()
  }

  private func validateProbabilities() throws {
    let maximumTemperature = 2.0
    if let temperature, !(0...maximumTemperature).contains(temperature) {
      throw reject(.temperature, "Use a temperature between zero and two.")
    }
    if let topP, topP <= 0 || topP > 1 || Float(topP) == 0 {
      throw reject(.topP, "Use a positive top_p of at most one.")
    }
    if let topK, topK < -1 {
      throw reject(.topK, "Use -1, zero or a positive top_k.")
    }
    if let minP, !(0...1).contains(minP) {
      throw reject(.minP, "Use a min_p between zero and one.")
    }
  }

  private func validatePenalties() throws {
    let maximumPenalty = 2.0
    let penalties = -maximumPenalty...maximumPenalty
    let maximumStops = 4
    let maximumScalars = 16_384
    if let repetitionPenalty, !Float(repetitionPenalty).isFinite || Float(repetitionPenalty) <= 0 {
      throw reject(.repetitionPenalty, "Use a positive repetition_penalty.")
    }
    if let presencePenalty, !penalties.contains(presencePenalty) {
      throw reject(.presencePenalty, "Use a presence_penalty between -2 and 2.")
    }
    if let frequencyPenalty, !penalties.contains(frequencyPenalty) {
      throw reject(.frequencyPenalty, "Use a frequency_penalty between -2 and 2.")
    }
    if logitBias?.isEmpty == false {
      throw reject(.logitBias, "SwiftLM does not support a nonempty logit_bias.")
    }
    if let stops = stop?.values,
      stops.count > maximumStops
        || stops.contains(where: { value in
          value.isEmpty || value.unicodeScalars.count > maximumScalars
        })
    {
      throw reject(.stop, "Provide up to four nonempty stop strings of at most 16384 characters.")
    }
  }

  func validateNormalizedGreedy(
    config: ServerConfig, container: ModelContainer, speculative: Bool = false
  ) async throws {
    guard normalizesGreedy else { return }
    guard (samplingTemperature ?? config.temp) == 0 else {
      throw ChatConstraint.invalid(
        .normalizeGreedy, "Set temperature to zero for normalize_greedy.")
    }
    guard !speculative, !config.mtp, config.mtpDrafter == nil else {
      throw ChatConstraint.invalid(
        .normalizeGreedy, "Use normalize_greedy without speculative decoding.")
    }
    let diffusion = await container.perform { $0.model.capabilities.contains(.blockDiffusion) }
    if diffusion {
      throw ChatConstraint.invalid(
        .normalizeGreedy, "Use normalize_greedy with an autoregressive model.")
    }
  }

  func generationSettings(in config: ServerConfig) -> SamplingSettings {
    SamplingSettings(
      maxTokens: maxTokens ?? maxCompletionTokens ?? config.maxTokens,
      temperature: samplingTemperature ?? config.temp,
      repeatPenalty: repetitionPenalty.map(Float.init) ?? config.repeatPenalty
    )
  }

  func samplingFilters(in config: ServerConfig?) -> SamplingFilters {
    let defaultTopK = 50
    let fallback = config == nil ? 0 : defaultTopK
    return SamplingFilters(
      topP: topP.map(Float.init) ?? config?.topP ?? 1,
      topK: max(0, topK ?? config?.topK ?? fallback),
      minP: minP.map(Float.init) ?? config?.minP ?? 0
    )
  }

  var samplingTemperature: Float? {
    let minimumTemperature: Float = 0.01
    return temperature.map { $0 == 0 ? 0 : max(minimumTemperature, Float($0)) }
  }

  func suppression(in container: ModelContainer) async throws -> Set<Int> {
    guard ignoresEOS else { return [] }
    return try await container.perform { context in
      var ids = context.generationStopIDs
      ids.formUnion(context.textHandler().additionalStopTokenIDs)
      let vocabulary: Int?
      switch context.model {
      case let model as FlintModel: vocabulary = model.vocabularySize
      case let model as Qwen2Model: vocabulary = model.vocabularySize
      case let model as Qwen3Model: vocabulary = model.vocabularySize
      case let model as LlamaModel: vocabulary = model.vocabularySize
      case let model as Qwen4MoEModel: vocabulary = model.vocabularySize
      default: vocabulary = nil
      }
      if let vocabulary, ids.count >= vocabulary, (0..<vocabulary).allSatisfy(ids.contains) {
        throw ChatConstraint.invalid(.ignoreEOS, "The model needs at least one non-stop token.")
      }
      return ids
    }
  }
}

// MARK: - SamplingSettings

struct SamplingSettings {
  let maxTokens: Int
  let temperature: Float
  let repeatPenalty: Float?
}

// MARK: - SamplingFilters

struct SamplingFilters {
  let topP: Float
  let topK: Int
  let minP: Float
}

// MARK: - ModelContext

extension ModelContext {
  var generationStopIDs: Set<Int> {
    var ids = Set(
      stopTokenIDs(
        eosTokenIDs: configuration.eosTokenIds,
        tokenizerEOS: tokenizer.eosTokenId,
        extraEOSTokens: configuration.extraEOSTokens,
        tokenID: tokenizer.convertTokenToId))
    if let id = tokenizer.unknownTokenId { ids.insert(id) }
    return ids
  }

  func textHandler(progress: TextTokenProgress? = nil) -> ObservedTokens<TextToolTokenLoopHandler> {
    let handler = TextToolTokenLoopHandler(
      tokenizer: tokenizer,
      stopStrings: configuration.effectiveStopStrings,
      format: configuration.toolCallFormat ?? .json)
    return ObservedTokens(handler, progress: progress)
  }
}
