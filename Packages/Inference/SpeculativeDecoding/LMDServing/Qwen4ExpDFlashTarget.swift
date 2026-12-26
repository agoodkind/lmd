//
//  Qwen4ExpDFlashTarget.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import DFlash
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Serial verification saves recurrent state in a dedicated cache.
public final class Qwen4ExpDFlashTarget: Module, DFlashPromptTarget {
  public let target: Qwen4ExpModel

  public init(_ target: Qwen4ExpModel) {
    self.target = target
    super.init()
  }

  public var dflashIsHybridGDN: Bool { false }

  public func newCache(parameters _: GenerateParameters?) throws -> [KVCache] {
    try target.newCache(parameters: nil)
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

  public func dflashEmbedTokens(_ tokens: MLXArray) -> MLXArray {
    target.embedTokens(tokens)
  }

  public func dflashLmHeadLogits(_ hiddenStates: MLXArray) -> MLXArray {
    target.projectLogits(hiddenStates)
  }

  public func dflashPromptInput(_ hidden: MLXArray) -> MLXArray {
    hidden[0..., (-1)..., 0...]
  }

  public func dflashHiddenStates(
    inputIDs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    let result = target.callCapturing(inputIDs, cache: cache, captureLayerIDs: captureLayerIDs)
    for entry in cache {
      if let list = entry as? CacheList {
        list.offset = list[0].offset
      } else if let recurrent = entry as? MambaCache {
        recurrent.offset += inputIDs.dim(1)
      }
    }
    return result
  }
}
