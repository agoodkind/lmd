//
//  Qwen4MoEModel+DFlash.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import DFlash
import MLX
import MLXLLM
import MLXLMCommon

extension Qwen4MoEModel: DFlashBatchTargetModel {
  public func dflashCheckTargetStorage() throws {
    try expertStreaming?.throwIfFailed()
  }

  public func dflashEmbedTokens(_ tokens: MLXArray) -> MLXArray {
    embedTokens(tokens)
  }

  public func dflashLmHeadLogits(_ hiddenStates: MLXArray) -> MLXArray {
    projectLogits(hiddenStates)
  }

  public func dflashForwardWithCapture(
    inputIDs: MLXArray,
    cache: [KVCache],
    captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    forwardWithCapture(inputIDs, cache: cache, captureLayerIDs: captureLayerIDs)
  }

  public var dflashIsHybridGDN: Bool { true }
  public var dflashUseTapeRollback: Bool { false }
}

// MARK: - Qwen4RecurrentCache

extension Qwen4RecurrentCache: DFlashRollbackCache {
  public func recordTape(tape _: MLXArray, k _: MLXArray, g _: MLXArray, qkv _: MLXArray) {
    // Qwen4 replays the accepted inputs to restore the n-gram and recurrent states together.
  }
}
