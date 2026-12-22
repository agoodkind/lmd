//
//  DFlashSerialDraft.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashSerialDraft")

/// A single producer owns the draft cache for the lifetime of a serial request.
struct DFlashSerialDraft {
  let backend: DFlashDraftBackend
  let model: DFlashDraftModel
  let cache: [ContextOnlyDraftKVCache]
  let maximum: Int
  let maskTail: MLXArray
  let usesTree: Bool
  var depth: DFlashVerificationDepth?
  var draftNs = 0
  var verifyNs = 0
  var proposed = 0

  struct Block {
    let tokens: MLXArray
    let accepted: Int
    let next: MLXArray?
    let hidden: MLXArray
    var draftNs = 0
    var verifyNs = 0
  }

  mutating func blockLength(remaining: Int, sampled: Bool) -> Int {
    if usesTree, depth == nil {
      depth = DFlashVerificationDepth(
        maximum: min(maximum, DFlashCandidateTree.maximumNodes + 1),
        sampled: sampled
      )
    }
    return max(1, depth?.blockLength(remaining: remaining) ?? min(maximum, remaining))
  }

  mutating func submit(
    target: any DFlashTargetModel,
    anchor: MLXArray,
    hidden: MLXArray,
    length: Int,
    mask: MLXArray?
  ) -> MLXArray {
    let start = DispatchTime.now().uptimeNanoseconds
    defer { draftNs += Int(DispatchTime.now().uptimeNanoseconds - start) }
    return backend.draftGreedy(
      targetModel: target,
      draftModel: model,
      draftCache: cache,
      stagedFirst: anchor,
      targetHidden: hidden,
      blockLen: length,
      maskTokenTail: maskTail,
      suppressTokenMask: mask
    )
  }

  mutating func verifyTree(
    target: DFlashCandidateTree.Target,
    input: DFlashDraftBackend.TreeInput,
    stops: Set<Int>,
    sampling: inout DFlashSampling
  ) throws -> Block {
    let started = DispatchTime.now().uptimeNanoseconds
    // Reserve one slot per primary proposal before considering alternatives.
    let slotsPerProposal = 2
    let budget = min(DFlashCandidateTree.maximumNodes, (input.blockLen - 1) * slotsPerProposal)
    let tree = backend.draftTree(
      targetModel: target.target,
      draftModel: model,
      draftCache: cache,
      input: input,
      nodeBudget: budget
    )
    let submission = budget > 0 ? Int(DispatchTime.now().uptimeNanoseconds - started) : 0
    draftNs += submission
    try Task.checkCancellation()
    let verifyStart = DispatchTime.now().uptimeNanoseconds
    let result = try tree.verifyTarget(
      target,
      anchor: input.stagedFirst,
      stops: stops,
      sampling: &sampling
    )
    let duration = Int(DispatchTime.now().uptimeNanoseconds - verifyStart)
    verifyNs += duration
    proposed += tree.nodes.count
    return Block(
      tokens: result.tokens,
      accepted: result.accepted,
      next: result.next,
      hidden: result.hidden,
      draftNs: submission,
      verifyNs: duration
    )
  }

  mutating func record(_ block: Block, proposed: Int) {
    depth?.record(
      proposed: proposed,
      accepted: block.accepted,
      draftNs: block.draftNs,
      verifyNs: block.verifyNs,
      replayNs: 0
    )
  }
}
