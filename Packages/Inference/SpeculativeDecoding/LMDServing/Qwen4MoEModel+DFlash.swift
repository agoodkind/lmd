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

  public func forwardBatchWithCapture(
    _ inputs: MLXArray, caches: [[KVCache]], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    let batchDimensions = 2
    precondition(
      inputs.ndim == batchDimensions && !caches.isEmpty
        && inputs.dim(0) == caches.count && inputs.dim(1) > 0,
      "Expected [batch, width] Qwen4 verification tokens.")
    precondition(
      caches.allSatisfy { $0.count == kvHeads.count },
      "Each Qwen4 request requires a cache for every layer.")
    if caches.count == 1 {
      return forwardWithCapture(inputs, cache: caches[0], captureLayerIDs: captureLayerIDs)
    }
    let layers = kvHeads.indices.map { index in
      Qwen4VerificationCache(rows: caches.map { $0[index] }, width: inputs.dim(1))
    }
    return forwardWithCapture(inputs, cache: layers, captureLayerIDs: captureLayerIDs)
  }
}

// MARK: - Qwen4RecurrentCache

extension Qwen4RecurrentCache: DFlashRollbackCache {
  public func recordTape(tape _: MLXArray, k _: MLXArray, g _: MLXArray, qkv _: MLXArray) {
    // Qwen4 replays the accepted inputs to restore the n-gram and recurrent states together.
  }
}
