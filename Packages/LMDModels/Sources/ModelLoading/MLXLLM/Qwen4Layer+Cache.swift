//
//  Qwen4Layer+Cache.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLX
import MLXLMCommon

public protocol Qwen4BatchCache: KVCache {
  var attentionRows: [CacheList] { get }

  func withRecurrentState(
    hasPLE: Bool,
    eosTokenID: Int,
    captureRow: (Int, ArraysCache) -> Void,
    forward: (ArraysCache) -> (MLXArray, MLXArray?)
  ) -> (MLXArray, MLXArray?)
}

// MARK: - Qwen4StateSlot

private enum Qwen4StateSlot {
  static let baseCount = 2
  static let features = baseCount
  static let tokens = features + 1
}

// MARK: - Qwen4Layer

extension Qwen4Layer {
  var recurrentSlotCount: Int {
    ple == nil ? Qwen4StateSlot.baseCount : Qwen4StateSlot.tokens + 1
  }

  func callAsFunction(
    _ input: MLXArray,
    ids: MLXArray,
    cache: KVCache?,
    capture: Bool,
    rotary: Qwen4Rotary?
  ) -> (
    MLXArray, MLXArray?
  ) {
    if linear != nil, let batch = cache as? any Qwen4BatchCache {
      return batch.withRecurrentState(
        hasPLE: ple != nil,
        eosTokenID: eosTokenID,
        captureRow: { index, rowCache in
          let row = index..<(index + 1)
          captureRollback(input[row], ids: ids[row], cache: rowCache)
        },
        forward: { forward(input, ids: ids, cache: $0, capture: capture) }
      )
    }
    captureRollback(input, ids: ids, cache: cache)
    return forward(input, ids: ids, cache: cache, capture: capture, rotary: rotary)
  }

  private func captureRollback(_ input: MLXArray, ids: MLXArray, cache: KVCache?) {
    guard let verification = cache as? Qwen4RecurrentCache else { return }
    verification.capture(slots: recurrentSlotCount) { [self] count, target in
      _ = forward(input[0..., ..<count], ids: ids[0..., ..<count], cache: target, capture: false)
    }
  }

  private func forward(
    _ input: MLXArray,
    ids: MLXArray,
    cache: KVCache?,
    capture: Bool,
    rotary: Qwen4Rotary? = nil
  ) -> (
    MLXArray, MLXArray?
  ) {
    let recurrent = cache as? ArraysCache
    let mask = recurrent?.makeMask(N: ids.dim(1))
    let hidden: MLXArray
    if let ple {
      let tokens = Qwen4StateSlot.tokens
      let features = Qwen4StateSlot.features
      let next = ple(
        input,
        ids: ids,
        mask: mask,
        previous: (recurrent?[tokens], recurrent?[features]),
        lengths: recurrent?.currentLengths
      )
      recurrent?[tokens] = next.tokens
      recurrent?[features] = next.features
      hidden = input + next.output
    } else {
      hidden = input
    }
    return mix(hidden, capture: capture) { [self] x in
      if let linear {
        return linear(x, mask: mask, cache: recurrent)
      }
      let dense = attention
      precondition(dense != nil, "Qwen4 requires a dense or a recurrent attention layer.")
      return dense.unsafelyUnwrapped(
        x,
        cache: cache as? CacheList,
        rotary: rotary,
        rows: (cache as? any Qwen4BatchCache)?.attentionRows
      )
    }
  }
}

// MARK: - Qwen4Text

extension Qwen4Text {
  func callAsFunction(
    _ ids: MLXArray,
    cache: [KVCache]?,
    capture: Set<Int>,
    embeddings: MLXArray? = nil,
    rotary: Qwen4Rotary? = nil
  ) -> (MLXArray, [Int: MLXArray]) {
    self(ids, embeddings: embeddings) { index, layer, hidden in
      layer(
        hidden,
        ids: ids,
        cache: cache?[index],
        capture: capture.contains(index),
        rotary: rotary
      )
    }
  }
}
