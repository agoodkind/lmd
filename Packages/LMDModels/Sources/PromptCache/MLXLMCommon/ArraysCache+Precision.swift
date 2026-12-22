//
//  ArraysCache+Precision.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX

extension RecurrentStatePrecision {
  package func configureGatedDelta(_ cache: [KVCache]) throws -> [KVCache] {
    guard self == .bf16 else { return cache }
    let recurrent = cache.compactMap { $0 as? ArraysCache }
    guard !recurrent.isEmpty else {
      throw KVCacheError(message: "BF16 recurrent storage requires a gated delta layer.")
    }
    for layer in recurrent { layer.setRecurrentState(self) }
    return cache
  }

  func validateRecurrentLayers(_ cache: [KVCache]) throws {
    guard self == .bf16 else { return }
    let recurrent = KVCacheTree.leaves(in: cache).compactMap { $0.cache as? ArraysCache }
    guard !recurrent.isEmpty, recurrent.allSatisfy({ $0.recurrentState == self }) else {
      throw KVCacheError(
        message: "BF16 requires compatible gated delta caches for every recurrent layer."
      )
    }
  }
}

// MARK: - ArraysCache

extension ArraysCache {
  public var recurrentState: RecurrentStatePrecision { deltaStorage ?? .fp32 }

  public func setRecurrentState(_ precision: RecurrentStatePrecision) {
    deltaStorage = precision
    normalizeDelta()
  }

  func storedDelta(_ delta: MLXArray?) -> MLXArray? {
    guard let deltaStorage else { return delta }
    return delta.map(deltaStorage.store)
  }

  func normalizeDelta() {
    if deltaStorage != nil, cache.indices.contains(1) {
      cache[1] = storedDelta(cache[1])
    }
  }

  // Evaluating the cast with the output lets MLX release the full precision matrix.
  public func committingDelta(_ output: MLXArray) -> MLXArray {
    guard recurrentState == .bf16, cache.indices.contains(1), let matrix = cache[1] else {
      return output
    }
    if let checkpoint = (self as? MambaCache)?.rollbackDelta {
      return MLX.depends(input: output, dependencies: [matrix, checkpoint])
    }
    return MLX.depends(input: output, dependencies: [matrix])
  }
}
