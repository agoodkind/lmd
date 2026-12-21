//
//  SpecPrefillDraft.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon

/// A draft must pass post-RoPE queries and keys to attentionWithCacheUpdate.
private protocol SpecPrefillDraft: LanguageModel {
  var vocabularySize: Int { get }
  var specPrefillContextLimit: Int { get }
}

// MARK: - SpecPrefillDraft

extension SpecPrefillDraft {
  var specPrefillContextLimit: Int { Int(Int32.max) }

  func attentionCache(length: Int) throws -> ([KVCache], [SpecPrefillAttentionCache]) {
    // Keep the recurrent state and local windows. Only full attention sees every scored key.
    var captures = [SpecPrefillAttentionCache]()
    let cache = try newCache(parameters: nil).map { layer -> any KVCache in
      if layer is MambaCache || layer is RotatingKVCache { return layer }
      guard type(of: layer) == KVCacheSimple.self else {
        throw SpecPrefillSelectionError("The draft requires a standard attention cache.")
      }
      let capture = SpecPrefillAttentionCache(promptLength: length)
      captures.append(capture)
      return capture
    }
    guard !captures.isEmpty else {
      throw SpecPrefillSelectionError("Choose a draft with at least one full attention layer.")
    }
    return (cache, captures)
  }
}

// MARK: - Qwen2Model

extension Qwen2Model: SpecPrefillDraft {}

// MARK: - Qwen3Model

extension Qwen3Model: SpecPrefillDraft {}

// MARK: - LlamaModel

extension LlamaModel: SpecPrefillDraft {}

// MARK: - Qwen35TextModel

extension Qwen35TextModel: SpecPrefillDraft {
  fileprivate var specPrefillContextLimit: Int { configuration.maxPositionEmbeddings }
}

// MARK: - Qwen35Model

extension Qwen35Model: SpecPrefillDraft {
  fileprivate var specPrefillContextLimit: Int { configuration.maxPositionEmbeddings }
}

// MARK: - SpecPrefillAttentionCache

private final class SpecPrefillAttentionCache: BaseKVCache, KVCacheAttentionProtocol {
  private let storage = KVCacheSimple()
  private let promptLength: Int
  private var query: MLXArray?

  override func innerState() -> [MLXArray] { storage.innerState() }

  override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
    let result = storage.update(keys: keys, values: values)
    offset = storage.offset
    return result
  }

  init(promptLength: Int) {
    self.promptLength = promptLength
    super.init()
  }

  func updateAndAttend(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
  ) -> MLXArray {
    if offset >= promptLength {
      query = queries
    }
    let history = update(keys: keys, values: values)
    return MLXFast.scaledDotProductAttention(
      queries: queries, keys: history.0, values: history.1, scale: scale, mask: mask)
  }

  func record(_ scorer: SpecPrefillScorer, step: Int) throws {
    guard offset == promptLength + step + 1, let query, let history = storage.currentKeyValues()
    else {
      throw SpecPrefillSelectionError("The draft did not capture the expected attention step.")
    }
    defer { self.query = nil }
    try scorer.record(queries: query, keys: history.keys, step: step)
  }
}

// MARK: - SpecPrefillPlan

extension SpecPrefillPlan {
  private func checkedTokens(_ tokens: [Int], vocabularySize: Int) throws -> [Int32] {
    try tokens[scoreRange].map { token -> Int32 in
      guard token >= 0, token < vocabularySize, let id = Int32(exactly: token) else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the draft vocabulary and prompt IDs.")
      }
      return id
    }
  }

  /// Score the uncached conversation suffix with eight sampled draft steps.
  /// Call inside the draft model container. Each request owns its caches and sampler.
  public func draftScores(
    model: any LanguageModel,
    tokens: [Int],
    contextLength: Int,
    prefillStepSize: Int,
    seed: UInt64?
  ) throws -> [Float] {
    try Task.checkCancellation()
    guard let draft = model as? any SpecPrefillDraft else {
      throw ModelFactoryError.invalidConfiguration(
        "Choose a supported Qwen or Llama draft with full attention.")
    }
    let range = scoreRange
    let lookahead = SpecPrefillScorer.defaultLookahead
    guard range.lowerBound >= 0, range.upperBound == tokens.count, !range.isEmpty,
      prefillStepSize > 0, range.count <= Int(Int32.max) - lookahead,
      min(contextLength, draft.specPrefillContextLimit) >= range.count + lookahead
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Match the plan to the prompt and reserve eight draft positions after the scored tokens."
      )
    }
    let scorer = try SpecPrefillScorer(tokenCount: range.count)
    let suffix = try checkedTokens(tokens, vocabularySize: draft.vocabularySize)
    let (cache, captures) = try draft.attentionCache(length: suffix.count)

    let prompt = MLXArray(suffix)
    let prefill = PrefillParameters(stepSize: prefillStepSize, chunking: .remainder)
    let maximumStep = 2_048
    let processed = try withError {
      try prefill.forEachChunk(total: suffix.count, maximumStepSize: maximumStep) { chunk in
        _ = draft(prompt[.newAxis, chunk], cache: cache)
        eval(cache)
      }
    }
    try Task.checkCancellation()
    let temperature: Float = 0.6
    let topP: Float = 0.95
    let sampler = TopPSampler(temperature: temperature, topP: topP, seed: seed)
    var logits = draft.nextTokenLogits(
      .init(tokens: prompt[.newAxis, processed...]), cache: cache, state: nil
    ).logits
    for step in 0..<lookahead {
      try Task.checkCancellation()
      let token = sampler.sample(logits: logits[0..., -1, 0...])
      try checkedEval(token)
      try Task.checkCancellation()
      logits =
        draft.nextTokenLogits(
          .init(tokens: token.reshaped(1, 1)), cache: cache, state: nil
        ).logits
      try checkedEval(logits)
      for layer in captures {
        try Task.checkCancellation()
        try layer.record(scorer, step: step)
      }
    }
    try Task.checkCancellation()
    return try scorer.importance()
  }
}
