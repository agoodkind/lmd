//
//  ChatCompletionRequest+Validation.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "ChatCompletionRequestValidation")

extension ChatCompletionRequest {
  static func decode(
    _ data: Data,
    config: ServerConfig,
    generate: Bool,
    serialDFlash: Bool
  ) throws -> Self {
    let decoded = try JSONDecoder().decode(Self.self, from: data)
    let request = generate ? decoded.applyingKVDefault(config) : decoded
    try request.validateSampling(generation: generate)
    try request.validateLogprobs()
    if generate { try request.validateAttentionFormat(config) }
    if generate, serialDFlash, request.kvBits != nil {
      throw ChatConstraint.invalid(.kvBits, "Omit kv_bits for serial DFlash generation.")
    }
    if config.flint { try request.validateTextOnly(for: "Flint") }
    if let family = config.indexedTextFamily, !config.isVision {
      try request.validateTextOnly(for: family)
    }
    if config.sparse != nil { try request.validateTextOnly(for: "SpecPrefill") }
    let activeDisk = generate && config.activeDisk != nil
    try request.validateCacheBits(vision: config.fullVisionContext, activeDisk: activeDisk)
    if activeDisk { try request.validateActiveDisk() }
    if let maximum = request.maxCompletionTokens, maximum < 1 {
      throw ChatConstraint.invalid(
        .maxCompletionTokens, "Use a positive max_completion_tokens value.")
    }
    if request.ignoresEOS, request.toolChoice == .noTools {
      throw ChatConstraint.invalid(.ignoreEOS, "Remove ignore_eos with tool_choice none.")
    }
    return request
  }

  private func validateLogprobs() throws {
    guard let count = topLogprobs else { return }
    let maximum = 20
    guard (0...maximum).contains(count) else {
      throw ChatConstraint.invalid(.topLogprobs, "Use top_logprobs from 0 through 20.")
    }
    guard count == 0 || logprobs == true else {
      throw ChatConstraint.invalid(
        .topLogprobs, "Set logprobs to true to request alternative tokens.")
    }
  }

  private func validateActiveDisk() throws {
    if try ChatConstraint.select(self) != nil {
      throw ChatConstraint.invalid(
        .responseFormat, "Active disk KV storage requires unconstrained generation.")
    }
    for message in messages {
      if case .parts(let parts) = message.content, parts.contains(where: { $0.type != "text" }) {
        throw ChatConstraint.invalid(.messages, "Active disk KV storage requires text input.")
      }
    }
  }

  func logprobTokenizer(
    in container: ModelContainer,
    config: ServerConfig,
    generate: Bool,
    dflash: Bool,
    draft: DraftModelRef?
  ) async throws -> (any MLXLMCommon.Tokenizer)? {
    guard generate, logprobs == true else { return nil }
    guard !dflash, !config.mtp || config.mtpDrafter != nil, !(draft?.model is DualModelMTP)
    else {
      throw ChatConstraint.invalid(.logprobs, "This speculative decoder cannot report logprobs.")
    }
    return try await container.perform { context in
      guard !context.model.capabilities.contains(.blockDiffusion) else {
        throw ChatConstraint.invalid(.logprobs, "Block diffusion cannot report logprobs.")
      }
      return context.tokenizer
    }
  }

  func validateModelInput(
    config: ServerConfig, container: ModelContainer, inklingDraft: Bool
  ) async throws {
    guard !config.isVision else { return }
    if config.modelId.lowercased().hasSuffix(".gguf"), messages.contains(where: \.hasImagePart) {
      throw ChatConstraint.invalid(
        .messages, "Load the GGUF with a matching vision projector before sending images.")
    }
    if config.mtp { try validateTextOnly(for: "This MTP model") }
    if inklingDraft { try validateTextOnly(for: "Inkling text DFlash2") }
    guard !config.fullVisionContext, messages.contains(where: \.hasImagePart) else { return }
    let acceptsImages = await container.perform { $0.model is any VLMModel }
    guard acceptsImages else {
      throw ChatConstraint.invalid(
        .messages, "This model accepts text only. Load a vision model before sending images.")
    }
  }
}

// MARK: - TextCompletionRequest

extension TextCompletionRequest {
  static func decode(_ data: Data, config: ServerConfig) throws -> Self {
    let request = try JSONDecoder().decode(Self.self, from: data).applyingKVDefault(config)
    try request.validateSampling()
    try request.validateAttentionFormat(config)
    try request.validateCacheBits(vision: config.glm4v, activeDisk: config.activeDisk != nil)
    return request
  }
}

// MARK: - SamplingRequest

extension SamplingRequest {
  func validateCacheBits(vision: Bool, activeDisk: Bool) throws {
    guard kvBits != nil else { return }
    if vision {
      throw ChatConstraint.invalid(.kvBits, "Omit kv_bits for this vision model.")
    }
    if activeDisk {
      throw ChatConstraint.invalid(.kvBits, "Omit kv_bits for active disk KV storage.")
    }
  }

  func validatedSuppression(
    config: ServerConfig, container: ModelContainer, speculative: Bool
  ) async throws -> Set<Int> {
    try await validateNormalizedGreedy(
      config: config, container: container, speculative: speculative)
    return try await suppression(in: container)
  }

  func validateCompression(config: ServerConfig, container: ModelContainer) async throws {
    try await validateKVCompression(
      kvBits, container: container, contextLength: config.flint ? nil : config.ctxSize)
  }
}
