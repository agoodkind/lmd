//
//  DFlashDraftBackend+Candidates.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashDraftBackendCandidates")

extension DFlashDraftBackend {
  struct BatchInput {
    let caches: [[ContextOnlyDraftKVCache]]
    let anchors: MLXArray
    let hidden: [MLXArray]
    let blockLen: Int
  }

  /// Each row starts with one verified token and drafts the same number of new tokens.
  func draftBatch(
    targetModel: any DFlashTargetModel,
    draftModel: DFlashDraftModel,
    input: BatchInput,
    suppress: MLXArray? = nil
  ) -> MLXArray {
    let (candidates, logits) = batchCandidates(
      targetModel: targetModel, draftModel: draftModel, input: input)
    let proposals: MLXArray
    if let selector = draftModel.selector {
      proposals = selector(
        hidden: candidates, logits: logits, anchor: input.anchors, suppress: suppress)
    } else {
      proposals = DFlashRuntime.greedyTokensWithMask(logits: logits, suppressTokenMask: suppress)
    }
    asyncEval(proposals)
    return proposals
  }

  func batchCandidates(
    targetModel: any DFlashTargetModel,
    draftModel: DFlashDraftModel,
    input: BatchInput
  ) -> (MLXArray, MLXArray) {
    let caches = input.caches
    let anchors = input.anchors
    let hidden = input.hidden
    let blockLen = input.blockLen
    precondition(blockLen > 1 && !hidden.isEmpty)
    precondition(anchors.shape == [hidden.count] && anchors.dtype == .uint32)
    precondition(
      caches.count == hidden.count && caches.allSatisfy { $0.count == draftModel.layers.count })
    let masks = MLXArray.full(
      [hidden.count, blockLen - 1], values: MLXArray(UInt32(draftModel.maskTokenID)))
    let tokens = concatenated([anchors[0..., .newAxis], masks], axis: 1)
    let output = draftModel.batch(
      noiseEmbedding: draftModel.noiseEmbedding(target: targetModel, tokens: tokens),
      targetHidden: hidden,
      caches: caches)
    let candidates = output[0..., 1..., 0...]
    return (candidates, targetModel.dflashLmHeadLogits(candidates))
  }

  struct TreeInput {
    let stagedFirst: MLXArray
    let targetHidden: MLXArray
    let blockLen: Int
    let maskTokenTail: MLXArray
    let suppressTokenMask: MLXArray?
  }

  func draftTree(
    targetModel: any DFlashTargetModel,
    draftModel: DFlashDraftModel,
    draftCache: [ContextOnlyDraftKVCache],
    input: TreeInput,
    nodeBudget: Int
  ) -> DFlashCandidateTree {
    let blockLen = input.blockLen
    let stagedFirst = input.stagedFirst
    let targetHidden = input.targetHidden
    let maskTokenTail = input.maskTokenTail
    let suppressTokenMask = input.suppressTokenMask
    guard blockLen > 1, nodeBudget > 0 else { return DFlashCandidateTree() }
    let (hidden, logits) = draftOutputs(
      targetModel: targetModel,
      draftModel: draftModel,
      draftCache: draftCache,
      stagedFirst: stagedFirst,
      targetHidden: targetHidden,
      blockLen: blockLen,
      maskTokenTail: maskTokenTail)
    if let selector = draftModel.selector {
      return selector.tree(
        hidden: hidden,
        logits: logits,
        anchor: stagedFirst,
        suppress: suppressTokenMask,
        nodeBudget: nodeBudget)
    }

    // A first-generation draft has no predecessor scores. Retain its greedy path.
    let allowed = suppressTokenMask.map { MLX.where($0, -Float.infinity, logits) } ?? logits
    let ids = argMax(allowed, axis: -1)
    let scores = allowed.max(axis: -1)
    eval(ids, scores)
    let tokens = ids.asArray(Int.self)
    let best = scores.asArray(Float.self)
    return DFlashCandidateTree(depth: blockLen - 1, nodeBudget: nodeBudget) { slot, _ in
      [(tokens[slot], best[slot])]
    }
  }
}
