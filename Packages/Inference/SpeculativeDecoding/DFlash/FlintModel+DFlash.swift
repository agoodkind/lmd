//
//  FlintModel+DFlash.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "FlintModelDFlash")

extension DFlashDraftConfiguration {
  private func matchesFlintMask(_ tokenizer: any Tokenizer, mask: Int, target: FlintConfiguration)
    -> Bool
  {
    guard acceptsTokenizer(tokenizer), let marker = tokenizer.convertIdToToken(mask),
      tokenizer.encode(text: marker, addSpecialTokens: false) == [mask]
    else { return false }
    return !target.matchesReleasedDraft || marker == FlintConfiguration.dflash2Mask
  }

  package func acceptsFlint(
    _ target: FlintConfiguration, tokenizer: any Tokenizer, context: Int, metadata: Data
  ) throws -> Bool {
    guard isQwen35DFlash2, context <= target.maxPositionEmbeddings,
      acceptsTarget(
        width: target.hiddenSize,
        vocabulary: target.vocabularySize,
        layers: target.layerCount,
        contextLength: context),
      let mask = dflashConfig?.maskTokenId, let layers = dflashConfig?.targetLayerIds,
      try target.acceptsDFlash2(
        mask: mask, layers: layers, blockSize: blockSize, metadata: metadata)
    else { return false }
    return matchesFlintMask(tokenizer, mask: mask, target: target)
  }
}

// MARK: - FlintModel

extension FlintModel: DFlashPromptTarget, DFlashWindowTarget {
  public var dflashIsHybridGDN: Bool { false }

  public func dflashEmbedTokens(_ tokens: MLXArray) -> MLXArray { embedTokens(tokens) }

  public func dflashLmHeadLogits(_ hiddenStates: MLXArray) -> MLXArray {
    projectLogits(hiddenStates)
  }

  public func dflashPromptInput(_ hidden: MLXArray) -> MLXArray { hidden[0..., (-1)..., 0...] }

  public func dflashHiddenStates(
    inputIDs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    // DFlash reserves index zero for the embedding. Flint numbers the decoder layers from zero.
    let layers = Set(captureLayerIDs.compactMap { $0 > 0 ? $0 - 1 : nil })
    let (hidden, features) = callCapturing(inputIDs, cache: cache, captureLayerIDs: layers)
    return (hidden, Dictionary(uniqueKeysWithValues: features.map { ($0.key + 1, $0.value) }))
  }

  public func dflashForwardWithCapture(
    inputIDs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    // Match ordinary one-token decoding for expert routing and quantized projections.
    // MLX evaluates the complete verification graph after all proposals have been scheduled.
    var logits = [MLXArray]()
    var captures = [Int: [MLXArray]]()
    for index in 0..<inputIDs.dim(1) {
      let (hidden, features) = dflashHiddenStates(
        inputIDs: inputIDs[0..., index..<(index + 1)],
        cache: cache,
        captureLayerIDs: captureLayerIDs)
      logits.append(projectLogits(hidden))
      for (layer, values) in features { captures[layer, default: []].append(values) }
    }
    return (concatenated(logits, axis: 1), captures.mapValues { concatenated($0, axis: 1) })
  }
}
