//
//  DFlashRuntime+Prompt.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashRuntimePrompt")

// Vision targets prepare pixels and token positions together before starting the producer.
package struct DFlashPreparedPrompt {
  package let cache: [KVCache]
  package let logits: MLXArray
  package let features: [Int: MLXArray]
  package let start: UInt64

  package init(cache: [KVCache], logits: MLXArray, features: [Int: MLXArray], start: UInt64) {
    self.cache = cache
    self.logits = logits
    self.features = features
    self.start = start
  }
}

// MARK: - DFlashPreparedTarget

package protocol DFlashPreparedTarget: DFlashTargetModel {
  func takePreparedPrompt() throws -> DFlashPreparedPrompt
}

// MARK: - DFlashWindowTarget

/// A sliding layer must retain rows that a rejected proposal could evict.
package protocol DFlashWindowTarget: DFlashTargetModel {
  func speculativeCache(rewindCapacity: Int) throws -> [KVCache]
}

// MARK: - DFlashPromptTarget

/// Targets that can update their caches and capture features independently of the vocabulary head.
public protocol DFlashPromptTarget: DFlashTargetModel {
  func dflashHiddenStates(
    inputIDs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray])

  func dflashPromptInput(_ hidden: MLXArray) -> MLXArray
}

// MARK: - DFlashPromptTarget

extension DFlashPromptTarget {
  func finalPromptLogits(_ hidden: MLXArray) throws -> MLXArray {
    let input = dflashPromptInput(hidden)
    try Task.checkCancellation()
    let logits = dflashLmHeadLogits(input)
    return contiguous(logits[0..., (-1)..., 0...])
  }

  public func dflashForwardWithCapture(
    inputIDs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    let (hidden, features) = dflashHiddenStates(
      inputIDs: inputIDs, cache: cache, captureLayerIDs: captureLayerIDs)
    return (dflashLmHeadLogits(hidden), features)
  }
}

// MARK: - DFlashRuntime

extension DFlashRuntime {
  static func promptChunk(
    target: any DFlashTargetModel,
    ids: MLXArray,
    cache: [KVCache],
    captures: Set<Int>,
    final: Bool
  ) throws -> (MLXArray?, [Int: MLXArray]) {
    guard let model = target as? any DFlashPromptTarget else {
      let result = target.dflashForwardWithCapture(
        inputIDs: ids, cache: cache, captureLayerIDs: captures)
      try Task.checkCancellation()
      return result
    }
    let (hidden, features) = model.dflashHiddenStates(
      inputIDs: ids, cache: cache, captureLayerIDs: captures)
    try Task.checkCancellation()
    // Finish the recurrent updates before the head converts its weights to the activation type.
    eval(hidden, cache, Array(features.values))
    try Task.checkCancellation()
    if DFlashDumper.isEnabled { return (model.dflashLmHeadLogits(hidden), features) }
    guard final else { return (nil, features) }
    return (try model.finalPromptLogits(hidden), features)
  }

  static func replayOutput(
    target: any DFlashTargetModel, ids: MLXArray, cache: [KVCache], dump: Bool
  ) -> MLXArray {
    if !dump, let model = target as? any DFlashPromptTarget {
      return model.dflashHiddenStates(inputIDs: ids, cache: cache, captureLayerIDs: []).0
    }
    return target.dflashForwardWithCapture(inputIDs: ids, cache: cache, captureLayerIDs: []).0
  }
}
