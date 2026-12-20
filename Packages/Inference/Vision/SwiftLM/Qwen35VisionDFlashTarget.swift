//
//  Qwen35VisionDFlashTarget.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Dispatch
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let log = AppLogger.logger(category: "Qwen35VisionDFlashTarget")

// The shared target owns the model. Each request owns its position delta and prepared cache.
final class Qwen35VisionDFlashTarget: Module, DFlashPreparedTarget {
  let target: MLXVLM.Qwen35
  private var positionState = LMOutput.State()
  private var hasImagePositions = false
  private var prompt: DFlashPreparedPrompt?

  init(_ target: MLXVLM.Qwen35) {
    self.target = target
    super.init()
  }

  var dflashIsHybridGDN: Bool { false }

  func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try target.newCache(parameters: parameters)
  }

  func prepare(
    _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    try target.prepare(input, cache: cache, state: state, prefill: prefill)
  }

  func callAsFunction(
    _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
  ) -> LMOutput {
    target(input, cache: cache, state: state)
  }

  func request(
    _ input: LMInput, layers: [Int], prefill: PrefillParameters
  ) throws -> Qwen35VisionDFlashTarget {
    try Task.checkCancellation()
    let start = DispatchTime.now().uptimeNanoseconds
    let cache = try newCache(parameters: nil)
    let (output, features) = try target.prepareCapturing(
      input, cache: cache, layers: Set(layers), prefill: prefill)
    guard let state = output.state, !layers.isEmpty,
      layers.allSatisfy({ features[$0]?.dim(1) == input.text.tokens.size })
    else {
      throw ModelFactoryError.invalidConfiguration("Incomplete Qwen35 vision draft features.")
    }
    let logits = contiguous(output.logits[0..., (-1)..., 0...])
    eval(logits, cache, Array(features.values))
    try Task.checkCancellation()
    let request = Qwen35VisionDFlashTarget(target)
    request.positionState = state
    request.hasImagePositions = true
    request.prompt = .init(cache: cache, logits: logits, features: indexed(features), start: start)
    return request
  }

  func takePreparedPrompt() throws -> DFlashPreparedPrompt {
    guard let prompt else {
      throw ModelFactoryError.invalidConfiguration(
        "Prepare a new prompt for each vision draft request.")
    }
    self.prompt = nil
    return prompt
  }

  func dflashEmbedTokens(_ tokens: MLXArray) -> MLXArray {
    target.draftEmbeddings(tokens)
  }

  func dflashLmHeadLogits(_ hiddenStates: MLXArray) -> MLXArray {
    target.draftLogits(hiddenStates)
  }

  func dflashForwardWithCapture(
    inputIDs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    precondition(hasImagePositions, "Missing the prepared Qwen35 image positions.")
    let (logits, features) = target.decodeCapturing(
      inputIDs,
      cache: cache,
      state: positionState,
      layers: Set(captureLayerIDs.map { $0 - 1 }))
    return (logits, indexed(features))
  }

  private func indexed(_ features: [Int: MLXArray]) -> [Int: MLXArray] {
    Dictionary(uniqueKeysWithValues: features.map { ($0.key + 1, $0.value) })
  }
}
