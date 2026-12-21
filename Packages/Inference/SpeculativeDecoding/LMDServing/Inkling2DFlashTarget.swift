//
//  Inkling2DFlashTarget.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import ArgumentParser
import DFlash
import Foundation
import LMDModels
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

/// Inkling records each loop input and the final normalized state.
public final class Inkling2DFlashTarget: Module, DFlashPreparedTarget {
  public let target: Inkling2
  private var prompt: DFlashPreparedPrompt?

  public init(_ target: Inkling2) {
    self.target = target
    super.init()
  }

  public var dflashIsHybridGDN: Bool { false }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try target.newCache(parameters: parameters)
  }

  public func prepare(
    _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    try target.prepare(input, cache: cache, state: state, prefill: prefill)
  }

  public func callAsFunction(
    _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
  ) -> LMOutput {
    target(input, cache: cache, state: state)
  }

  public func validate(
    _ config: DFlashDraftConfiguration, metadata: Data, tokenizer: any Tokenizer, context: Int?
  ) throws {
    let profile = try Inkling2DraftProfile(target.config)
    try profile.validateMiniDraft(metadata)
    let limit = context ?? profile.maximum
    let text = target.config.textConfiguration
    guard limit <= profile.maximum,
      let draft = config.inklingSelection(
        width: text.hiddenSize,
        vocabulary: text.vocabularySize,
        visits: profile.visits,
        context: limit),
      profile.accepts(
        mask: draft.mask,
        captures: draft.captures,
        topK: draft.topK,
        cap: draft.cap,
        block: draft.block),
      config.acceptsTokenizer(tokenizer),
      let symbol = tokenizer.convertIdToToken(draft.mask),
      tokenizer.encode(text: symbol, addSpecialTokens: false) == [draft.mask],
      !profile.matchesMini || symbol == Inkling2DraftProfile.maskLabel
    else {
      throw ValidationError(
        "Check the Inkling DFlash2 visits, score cap, mask, dimensions and context.")
    }
  }

  private func state(_ visits: [Int]) -> LMOutput.State {
    var state = LMOutput.State()
    state[mtpEmitFlagKey] = true
    state[mtpTargetLayerIdsKey] = visits
    return state
  }

  private func indexed(_ features: MLXArray, visits: [Int]) -> [Int: MLXArray] {
    let width = target.config.textConfiguration.hiddenSize
    return Dictionary(
      uniqueKeysWithValues: visits.enumerated().map { index, visit in
        let start = index * width
        return (visit + 1, features[.ellipsis, start..<(start + width)])
      })
  }

  public func request(
    _ input: LMInput, layers: [Int], blockSize: Int, prefill: PrefillParameters
  ) throws -> Inkling2DFlashTarget {
    try Task.checkCancellation()
    let profile = try Inkling2DraftProfile(target.config)
    guard !layers.isEmpty, layers == layers.sorted(), Set(layers).count == layers.count,
      layers.allSatisfy({ (0...profile.visits).contains($0) }),
      input.audio == nil, input.video == nil, input.text.tokens.size > 0,
      input.text.tokens.size == input.text.tokens.dim(-1),
      input.text.tokens.size <= profile.maximum
    else {
      throw ValidationError(
        "Supply a single Inkling text or image prompt within the model context.")
    }
    let start = DispatchTime.now().uptimeNanoseconds
    let cache = try target.draftCache(blockSize: blockSize)
    let prepared = try target.prepare(input, cache: cache, state: state(layers), prefill: prefill)
    let width = layers.count * target.config.textConfiguration.hiddenSize
    guard case .logits(let output) = prepared, let captures = output.state?[mtpLastHiddenStatesKey],
      captures.shape == [1, input.text.tokens.size, width]
    else {
      throw ValidationError("Inkling returned incomplete draft features.")
    }
    for case let visit as CacheList in cache { visit.offset = visit[0].offset }
    eval(output.logits, cache, captures)
    try Task.checkCancellation()
    let result = Inkling2DFlashTarget(target)
    result.prompt = .init(
      cache: cache,
      logits: output.logits,
      features: indexed(captures, visits: layers),
      start: start)
    return result
  }

  package func takePreparedPrompt() throws -> DFlashPreparedPrompt {
    guard let prompt else { throw ValidationError("Prepare a fresh Inkling DFlash2 prompt.") }
    self.prompt = nil
    return prompt
  }

  public func dflashEmbedTokens(_ tokens: MLXArray) -> MLXArray { target.draftEmbeddings(tokens) }
  public func dflashLmHeadLogits(_ hiddenStates: MLXArray) -> MLXArray {
    target.draftScores(hiddenStates)
  }

  public func dflashForwardWithCapture(
    inputIDs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    let visits = captureLayerIDs.map { $0 - 1 }.sorted()
    let result = target(.init(tokens: inputIDs), cache: cache, state: state(visits))
    // Each convolution cache records one complete verification window for partial rewinds.
    for case let visit as CacheList in cache { visit.offset = visit[0].offset }
    let features = result.state?[mtpLastHiddenStatesKey]
    precondition(features != nil, "Inkling must return the requested visit states.")
    var captures: [Int: MLXArray] = [:]
    if let features { captures = indexed(features, visits: visits) }
    return (result.logits, captures)
  }
}
