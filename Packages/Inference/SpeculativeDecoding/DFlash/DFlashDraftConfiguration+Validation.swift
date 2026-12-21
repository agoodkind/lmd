//
//  DFlashDraftConfiguration+Validation.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashDraftConfigurationValidation")

extension DFlashDraftConfiguration {
  private enum Shape {
    static let flashNextWidth = 2_560
    static let vocabulary = 248_320
    static let flashNextLayers = 48
    static let padding = 248_077
    static let endOfText = 248_044
    static let messageStart = 248_045
    static let messageEnd = 248_046
    static let thoughtStart = 248_068
    static let thoughtEnd = 248_069
    static let markers = [
      endOfText: "<|endoftext|>", messageStart: "<|im_start|>", messageEnd: "<|im_end|>",
      thoughtStart: "<think>", thoughtEnd: "</think>",
    ]
    static let largeWidth = 5_120
    static let largeLayers = 64
    static let audioStart = 248_070
    static let rotaryPair = 2
    static let kernelSize = 2
  }

  public var isDFlash2: Bool { architectures.contains("DFlash2DraftModel") }
  public var isQwen35DFlash2: Bool { isDFlash2 && isCausal == false }
  package var usesDeclaredMaskSidecar: Bool { dflashConfig?.maskSource == .sidecar }

  package func acceptsMoEDraft(_ family: Qwen35MoEDraft, tokenizer: any Tokenizer) -> Bool {
    acceptsQwenDraft(.moe(family), tokenizer: tokenizer)
  }

  package func acceptsExplicitNativeTokenizer(_ tokenizer: any Tokenizer) -> Bool {
    let token = Qwen35MoEDraft.explicitMaskToken
    guard let mask = dflashConfig?.maskTokenId,
      tokenizer.convertIdToToken(mask) == token, tokenizer.convertTokenToId(token) == mask,
      tokenizer.encode(text: token, addSpecialTokens: false) == [mask]
    else { return false }
    return tokenizer.eosTokenId != mask && tokenizer.bosToken != token
      && tokenizer.unknownToken != token
  }

  package func acceptsFlashNext(tokenizer: any Tokenizer, context: Int) -> Bool {
    acceptsTarget(
      width: Shape.flashNextWidth,
      vocabulary: Shape.vocabulary,
      layers: Shape.flashNextLayers,
      contextLength: context)
      && acceptsQwenDraft(.flashNext, tokenizer: tokenizer)
  }

  private func acceptsQwenDraft(_ profile: QwenDFlash2Profile, tokenizer: any Tokenizer) -> Bool {
    guard isQwen35DFlash2, let features = dflashConfig,
      profile.matchesProjection(
        width: hiddenSize,
        targetLayers: numTargetLayers,
        layers: numHiddenLayers,
        intermediate: intermediateSize),
      QwenDFlash2Profile.matchesAttention(
        vocabulary: vocabularySize,
        heads: numAttentionHeads,
        kvHeads: numKeyValueHeads,
        headDim: headDim,
        window: slidingWindow),
      QwenDFlash2Profile.matchesSelector(
        mask: features.maskTokenId,
        group: features.convGroupSize,
        kernel: features.convKernelSize,
        rank: features.selectorRank,
        topK: features.selectorTopK),
      profile.matchesCaptures(
        block: blockSize,
        theta: ropeTheta,
        captures: features.targetLayerIds)
    else { return false }
    // GGUF converters can spell the otherwise unused embedding row as a padding token.
    if let token = tokenizer.convertIdToToken(Shape.padding) {
      guard case .moe = profile, token == "[PAD248077]",
        tokenizer.convertTokenToId(token) == Shape.padding
      else { return false }
    }
    return Shape.markers.allSatisfy { id, token in
      tokenizer.convertIdToToken(id) == token && tokenizer.convertTokenToId(token) == id
    }
  }

  public func acceptsTokenizer(_ tokenizer: any Tokenizer) -> Bool {
    guard let mask = dflashConfig?.maskTokenId, let token = tokenizer.convertIdToToken(mask),
      tokenizer.convertTokenToId(token) == mask
    else { return false }
    // The released 27B draft uses the audio-start embedding as its noise token.
    if isQwen35DFlash2, hiddenSize == Shape.largeWidth, vocabularySize == Shape.vocabulary,
      numTargetLayers == Shape.largeLayers
    {
      return mask == Shape.audioStart && token == "<|audio_start|>"
    }
    return true
  }

  public func acceptsTarget(
    width: Int, vocabulary: Int, layers: Int, contextLength: Int? = nil
  ) -> Bool {
    acceptsGeometry(
      width: width,
      vocabulary: vocabulary,
      layers: layers,
      contextLength: contextLength,
      finalVisit: false)
  }

  package struct InklingSelection {
    package let mask: Int
    package let captures: [Int]
    package let topK: Int
    package let cap: Float
    package let block: Int
  }

  package func inklingSelection(width: Int, vocabulary: Int, visits: Int, context: Int)
    -> InklingSelection?
  {
    guard isQwen35DFlash2, let settings = dflashConfig,
      let mask = settings.maskTokenId, let captures = settings.targetLayerIds,
      let topK = settings.selectorTopK, let cap = settings.finalLogitSoftcapping,
      settings.selectorSoftcapMode == "after_correction",
      acceptsGeometry(
        width: width,
        vocabulary: vocabulary,
        layers: visits,
        contextLength: context,
        finalVisit: true)
    else { return nil }
    return InklingSelection(mask: mask, captures: captures, topK: topK, cap: cap, block: blockSize)
  }

  private func acceptsGeometry(
    width: Int, vocabulary: Int, layers: Int, contextLength: Int?, finalVisit: Bool
  ) -> Bool {
    guard width == hiddenSize, vocabulary == vocabularySize, layers > 0,
      let targets = dflashConfig?.targetLayerIds, !targets.isEmpty
    else { return false }
    // Qwen4 captures the input to the next layer. Qwen3.5 captures each layer's output,
    // including the output of its final layer.
    if isDFlash2, !isQwen35DFlash2 { return targets.allSatisfy { $0 >= 0 && $0 < layers - 1 } }
    guard architectures == [isDFlash2 ? "DFlash2DraftModel" : "DFlashDraftModel"],
      modelType == "qwen3",
      numTargetLayers == layers, Set(targets).count == targets.count,
      targets.allSatisfy({ $0 >= 0 && ($0 < layers || (finalVisit && $0 == layers)) }),
      let mask = dflashConfig?.maskTokenId, mask >= 0, mask < vocabulary,
      isCausal != true, dflashConfig?.causalHead != true,
      hiddenAct == nil || hiddenAct == "silu", ropeScaling == nil,
      ropeParameters?.ropeType == nil || ropeParameters?.ropeType == "default",
      ropeParameters == nil || ropeParameters?.ropeTheta == ropeTheta,
      ropeTheta.isFinite, ropeTheta > 0, rmsNormEps.isFinite, rmsNormEps > 0,
      blockSize > 1, blockSize <= maxPositionEmbeddings, blockSize <= Int32.max,
      numHiddenLayers > 0, layerTypes.count == numHiddenLayers,
      intermediateSize > 0, intermediateSize <= Int32.max,
      numKeyValueHeads > 0, numAttentionHeads > 0,
      numAttentionHeads.isMultiple(of: numKeyValueHeads),
      headDim > 0, headDim.isMultiple(of: Shape.rotaryPair),
      numAttentionHeads <= Int(Int32.max) / headDim,
      hiddenSize > 0, targets.count <= Int(Int32.max) / hiddenSize
    else { return false }
    if let contextLength, contextLength <= 0 || contextLength > maxPositionEmbeddings {
      return false
    }
    if isQwen35DFlash2 {
      guard let window = slidingWindow, window <= Int32.max,
        maxPositionEmbeddings <= Int32.max, vocabularySize <= Int32.max,
        !attentionBias, !tieWordEmbeddings, useSlidingWindow == true,
        dflashConfig?.convKernelSize == Shape.kernelSize,
        dflashConfig?.outputMultiplier == nil || dflashConfig?.outputMultiplier == 1,
        finalVisit
          || (dflashConfig?.finalLogitSoftcapping == nil
            && dflashConfig?.selectorSoftcapMode != "after_correction")
      else { return false }
      return true
    }
    return slidingWindow == nil && useSlidingWindow != true
      && layerTypes.allSatisfy { $0 == "full_attention" }
  }
}
