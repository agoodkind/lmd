//
//  DFlashDraftModel+Features.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let log = AppLogger.logger(category: "DFlashDraftModelFeatures")

extension DFlashDraftModel {
  public var captureWidth: Int { args.hiddenSize * targetLayerIDs.count }

  // The GGUF target can round the Ornith mask row to zero. Keep its BF16 copy separate
  // from the trainable draft parameters and replace only the unverified positions.
  package struct MaskEmbedding {
    private static let embeddingSize = 3_072
    let row: MLXArray
    let fileURL: URL

    package init(directory: URL, requireFinite: Bool = false) throws {
      let url = directory.appendingPathComponent("mask_embedding.safetensors")
      let weights = try loadArrays(url: url)
      guard weights.count == 1, let embedding = weights["mask_embedding"],
        embedding.dtype == .bfloat16, embedding.shape == [Self.embeddingSize],
        !requireFinite || all(isFinite(embedding)).item(Bool.self)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Provide the Ornith BF16 mask_embedding vector with 3072 elements.")
      }
      self.row = embedding
      self.fileURL = url
    }

    func noise(anchors: MLXArray, length: Int) -> MLXArray {
      let masks = broadcast(
        row.asType(anchors.dtype), to: [anchors.dim(0), length - 1, anchors.dim(-1)])
      return concatenated([anchors, masks], axis: 1)
    }
  }

  package var maskEmbeddingURL: URL? { maskEmbedding?.fileURL }

  func noiseEmbedding(target: any DFlashTargetModel, tokens: MLXArray) -> MLXArray {
    guard let maskEmbedding else { return target.dflashEmbedTokens(tokens) }
    let anchors = target.dflashEmbedTokens(tokens[0..., ..<1])
    return maskEmbedding.noise(anchors: anchors, length: tokens.dim(1))
  }

  /// Pack only the captured context. Convolution always sees a separate fixed-length block per row.
  func batch(
    noiseEmbedding: MLXArray, targetHidden: [MLXArray], caches: [[ContextOnlyDraftKVCache]]
  ) -> MLXArray {
    let captureRank = 3
    var start = 0
    let ranges = targetHidden.map { capture in
      precondition(capture.ndim == captureRank && capture.dim(0) == 1 && capture.dim(1) > 0)
      let end = start + capture.dim(1)
      defer { start = end }
      return start..<end
    }
    let projected = projectTargetHidden(concatenated(targetHidden, axis: 1))
    var states = noiseEmbedding
    for (index, layer) in layers.enumerated() {
      states = layer(
        states,
        targetHidden: projected,
        context: .packed(ranges: ranges, caches: caches.map { $0[index] }))
    }
    return norm(states)
  }

  func normalizedWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
    guard args.isQwen35DFlash2 else { return weights }
    // Transformers saves embedding tables with a weight suffix. The native selector uses parameters.
    var result = weights
    for table in [
      "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
    ]
    where result[table] == nil {
      result[table] = result.removeValue(forKey: table + ".weight")
    }
    return result
  }
}

// MARK: - DFlashDraftConfiguration

extension DFlashDraftConfiguration {
  func makeSelector() -> DFlashCandidateSelector? {
    guard isDFlash2, let draft = dflashConfig, let rank = draft.selectorRank,
      let topK = draft.selectorTopK
    else { return nil }
    return DFlashCandidateSelector(
      width: hiddenSize,
      vocabulary: vocabularySize,
      rank: rank,
      topK: topK,
      multiplier: draft.outputMultiplier ?? 1,
      softcap: draft.finalLogitSoftcapping,
      capAfterCorrection: draft.selectorSoftcapMode == "after_correction")
  }
}
