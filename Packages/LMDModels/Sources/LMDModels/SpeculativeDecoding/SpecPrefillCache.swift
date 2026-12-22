//
//  SpecPrefillCache.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon

/// A single request uses compact attention masks and the prompt's original rotary positions.
/// BaseKVCache omits a serialization name. A dense prefix cannot represent the missing rows.
public final class SpecPrefillCache: BaseKVCache, SparsePromptCache {
  private struct Failure: LocalizedError {
    let errorDescription: String?

    init(_ message: String) { errorDescription = message }
  }

  private final class Plan {
    let model: ObjectIdentifier
    let tokenCount: Int
    let prefix: Int
    let runs: [Range<Int>]
    let recurrent: [ObjectIdentifier?]

    init(
      model: any LanguageModel, tokenCount: Int, prefix: Int, runs: [Range<Int>], layers: [KVCache]
    ) throws {
      var end = prefix
      for run in runs {
        guard !run.isEmpty, run.lowerBound >= end, run.upperBound < tokenCount else {
          throw Failure("Use ordered, disjoint ranges after the prefix and before the final token.")
        }
        end = run.upperBound
      }
      self.model = ObjectIdentifier(model)
      self.tokenCount = tokenCount
      self.prefix = prefix
      self.runs = runs
      recurrent = layers.map { ($0 as? MambaCache).map(ObjectIdentifier.init) }
    }
  }

  private let plan: Plan
  private let layer: Int
  private let storage: KVCacheSimple
  private var skipped = 0

  private init(_ plan: Plan, layer: Int, storage: KVCacheSimple) {
    self.plan = plan
    self.layer = layer
    self.storage = storage
    super.init()
    offset = storage.offset
  }

  /// Use absolute, ascending ranges that exclude the last prompt token.
  /// When supplying a verified dense prefix, pass only the uncached suffix to TokenIterator.
  public static func make(
    for model: any LanguageModel,
    tokenCount: Int,
    retaining runs: [Range<Int>],
    parameters: GenerateParameters,
    cachedPrefix: [KVCache]? = nil
  ) throws -> [KVCache] {
    try Task.checkCancellation()
    let qwen = (model as? Qwen35Model)?.languageModel ?? (model as? Qwen35TextModel)
    guard model is Qwen2Model || model is Qwen3Model || model is LlamaModel || qwen != nil,
      qwen?.streamsExperts != true,
      let dimensions = model as? any KVCacheDimensionProvider,
      case .compressed(let width) = dimensions.kvCacheStart
    else {
      throw Failure("Choose a resident Qwen2, Qwen3, Qwen3.5, Qwen3.8 or Llama text target.")
    }
    guard tokenCount > 0, tokenCount <= Int32.max, (parameters.maxTokens ?? 0) >= 0,
      (parameters.maxTokens ?? 0) <= Int(Int32.max) - tokenCount
    else { throw Failure("Check the SpecPrefill prompt and generation lengths.") }
    try parameters.validateSparsePromptCache()
    let fresh = try model.newCache(parameters: parameters)
    let existing = cachedPrefix ?? fresh
    guard fresh.count == existing.count, dimensions.kvHeads.count == fresh.count,
      let attention = fresh.firstIndex(where: { type(of: $0) == KVCacheSimple.self })
    else { throw Failure("SpecPrefill requires at least one full-attention layer.") }
    let prefix = existing[attention].offset
    guard prefix >= 0, prefix < tokenCount else {
      throw Failure("Leave at least one prompt token after the cached prefix.")
    }

    let request = try Plan(
      model: model, tokenCount: tokenCount, prefix: prefix, runs: runs, layers: fresh)
    return try existing.enumerated().map { index, cache in
      guard type(of: cache) == type(of: fresh[index]) else {
        throw Failure("Match each cached layer to the target's attention schedule.")
      }
      if let target = fresh[index] as? MambaCache, let source = cache as? MambaCache,
        let qwen
      {
        try restoreSparsePrefix(source, into: target, prefix: prefix, config: qwen.configuration)
        return target
      }
      guard type(of: cache) == KVCacheSimple.self, cache.offset == prefix else {
        throw Failure("Supply aligned full-attention caches.")
      }
      let resident = KVCacheSimple()
      if prefix > 0 {
        guard let (keys, values) = cache.currentKeyValues(),
          keys.shape == [1, dimensions.kvHeads[index], prefix, width],
          keys.shape == values.shape, keys.dtype == values.dtype
        else { throw Failure("Supply a contiguous prefix for one sequence.") }
        resident.state = [keys, values]
      }
      return SpecPrefillCache(request, layer: index, storage: resident)
    }
  }

  private static func restoreSparsePrefix(
    _ source: MambaCache, into target: MambaCache, prefix: Int, config: Qwen35TextConfiguration
  ) throws {
    let state = source.state
    let recurrentSlots = 2
    guard source.offset == 0, source.innerState().count == state.count,
      source.recurrentState == target.recurrentState,
      state.count == (prefix > 0 ? recurrentSlots : 0)
    else { throw Failure("Supply an unpadded Qwen3.5 recurrent prefix.") }
    guard prefix > 0 else { return }
    let keyWidth = config.linearNumKeyHeads * config.linearKeyHeadDim
    let valueWidth = config.linearNumValueHeads * config.linearValueHeadDim
    let convolutionWidth = keyWidth + keyWidth + valueWidth
    let matrix = [
      1, config.linearNumValueHeads, config.linearValueHeadDim, config.linearKeyHeadDim,
    ]
    guard state[0].shape == [1, config.linearConvKernelDim - 1, convolutionWidth],
      state[0].dtype.isFloatingPoint, state[1].shape == matrix,
      state[1].dtype == target.recurrentState.dtype
    else { throw Failure("Check the convolution and recurrent tensors for the target layer.") }
    target.state = state.map { $0[.ellipsis] }
  }

  override public var ropeOffset: RoPEOffset { .scalar(offset + skipped) }

  override public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
    let result = storage.update(keys: keys, values: values)
    offset = storage.offset
    return result
  }

  override public func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
    storage.currentKeyValues()
  }

  override public func innerState() -> [MLXArray] { storage.innerState() }

  override public func copy() -> any KVCache {
    let copied = KVCacheSimple()
    if offset > 0 { copied.state = storage.state.map { $0[.ellipsis] } }
    let clone = SpecPrefillCache(plan, layer: layer, storage: copied)
    clone.skipped = skipped
    return clone
  }

  public func preparePrompt(
    _ input: LMInput,
    model: any LLMModel,
    cache: [KVCache],
    state: LMOutput.State?,
    prefill: PrefillParameters
  ) throws -> PrepareResult {
    try Task.checkCancellation()
    let text = input.text
    let total = plan.tokenCount - plan.prefix
    guard plan.model == ObjectIdentifier(model), state == nil, text.tokens.ndim == 1,
      text.tokens.size == total, text.mask == nil, input.multimodalTokenTypes == nil,
      input.image == nil, input.audio == nil, input.video == nil,
      cache.count == plan.recurrent.count,
      cache.enumerated().allSatisfy({ index, entry in
        if let expected = plan.recurrent[index] {
          guard let recurrent = entry as? MambaCache else { return false }
          return ObjectIdentifier(recurrent) == expected
        }
        guard let attention = entry as? SpecPrefillCache else { return false }
        return attention.plan === plan && attention.layer == index
          && attention.offset == plan.prefix
      })
    else { throw Failure("Use one fresh SpecPrefill cache with its original text prompt.") }
    let kickoff = plan.tokenCount - 1
    let retained = plan.runs.reduce(0) { $0 + $1.count }
    let fullRetention = retained == total - 1

    let layers = cache.compactMap { $0 as? SpecPrefillCache }
    let recurrent = cache.compactMap { $0 as? MambaCache }
    // A canceled hybrid prefill must restore the convolution, matrix and
    // attention history together before another attempt uses the same prefix.
    let snapshots = recurrent.map { layer in
      let saved = MambaCache()
      layer.copyContents(to: saved)
      return saved
    }
    var complete = false
    defer {
      if !complete, fullRetention || !recurrent.isEmpty {
        for (saved, target) in zip(snapshots, recurrent) { saved.copyContents(to: target) }
        for attention in layers {
          attention.storage.trim(attention.offset - plan.prefix)
          attention.offset = plan.prefix
          attention.skipped = 0
        }
      }
    }
    if fullRetention {
      // Use the ordinary chunk boundaries and check for cancellation after the last chunk.
      var pass = prefill
      pass.checksCancellation = true
      let result = try model.prepareAll(text, cache: cache, state: state, prefill: pass)
      try Task.checkCancellation()
      complete = true
      return result
    }
    try processRuns(text, model: model, cache: cache, layers: layers, prefill: prefill)
    try Task.checkCancellation()
    guard layers.allSatisfy({ $0.offset == plan.prefix + retained }) else {
      throw Failure("SpecPrefill did not cache exactly the selected prompt tokens.")
    }
    // TokenIterator processes the last token once, then appends generated positions.
    for attention in layers { attention.skipped = kickoff - attention.offset }
    complete = true
    return .tokens(text[(total - 1)...])
  }

  private func processRuns(
    _ text: LMInput.Text,
    model: any LLMModel,
    cache: [KVCache],
    layers: [SpecPrefillCache],
    prefill: PrefillParameters
  ) throws {
    let total = plan.tokenCount - plan.prefix
    var processed = 0
    for run in plan.runs {
      try Task.checkCancellation()
      let begin = run.lowerBound - plan.prefix
      for attention in layers { attention.skipped = begin - processed }
      var pass = prefill.pass(after: begin, of: total)
      pass.checksCancellation = true
      if pass.chunking == .unchunked {
        pass.chunking = .balanced
        pass.stepSize = run.count
      }
      processed += try pass.forEachChunk(total: run.count, reserving: 0) { chunk in
        let range = (begin + chunk.lowerBound)..<(begin + chunk.upperBound)
        _ = model(text[.newAxis, range], cache: cache, state: nil)
        eval(cache)
      }
    }
  }
}
