//
//  DFlashCandidateTree+Verification.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashCandidateTreeVerification")

extension DFlashCandidateTree {
  struct Target {
    let target: any DFlashTargetModel
    let cache: [KVCache]
    let captureLayerIDs: Set<Int>
    let layerIDs: [Int]
    let start: Int
  }

  struct Verification {
    let tokens: MLXArray
    let accepted: Int
    let next: MLXArray
    let hidden: MLXArray
  }

  func verifyTarget(
    _ context: Target, anchor: MLXArray, stops: Set<Int>, sampling: inout DFlashSampling
  ) throws -> Verification {
    var hiddenRows: [MLXArray] = []
    let result = try verify(anchor: anchor.item(Int.self), stops: stops) { id in
      try Task.checkCancellation()
      let ids = MLXArray([UInt32(id)])[.newAxis]
      let (logits, captures) = context.target.dflashForwardWithCapture(
        inputIDs: ids, cache: context.cache, captureLayerIDs: context.captureLayerIDs)
      let hidden = extractContextFeatureFromDict(
        capturedDict: captures, targetLayerIDs: context.layerIDs)
      let next = sampling.draw(logits[0..., 0, 0...])
      eval(hidden, next)
      hiddenRows.append(hidden)
      for case let cache as MambaCache in context.cache where !(cache is DFlashRollbackCache) {
        cache.offset = context.start + hiddenRows.count
      }
      return next.item(Int.self)
    }
    try Task.checkCancellation()
    let tokens = MLXArray(result.committed.map(UInt32.init))
    let next = MLXArray([UInt32(result.next)])
    let hidden = concatenated(hiddenRows, axis: 1)
    eval(hidden)
    return Verification(
      tokens: tokens, accepted: result.committed.count - 1, next: next, hidden: hidden)
  }
}
