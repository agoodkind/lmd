//
//  QwenDFlash2Profile.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

/// The DFlash2 weights and the target checkpoint must agree on every field.
public enum QwenDFlash2Profile: Sendable {
  case flashNext
  case moe(Qwen35MoEDraft)

  public func matchesProjection<Value: BinaryInteger>(
    width: Value,
    targetLayers: Value,
    layers: Value,
    intermediate: Value?
  ) -> Bool {
    let moeLayers = 6
    let flashLayers = 5
    let flashWidth = 2_560
    let flashTargetLayers = 48
    let qwenIntermediate = 6_144
    let ornithIntermediate = 9_216
    let flashIntermediate = 7_680
    guard let intermediate else { return false }
    switch self {
    case .moe(.qwen36):
      return width == Qwen35MoEDraft.qwenWidth && targetLayers == Qwen35MoEDraft.qwenLayers
        && layers == moeLayers && intermediate == qwenIntermediate
    case .moe(.ornith):
      return width == Qwen35MoEDraft.ornithWidth && targetLayers == Qwen35MoEDraft.ornithLayers
        && layers == moeLayers && intermediate == ornithIntermediate
    case .flashNext:
      return width == flashWidth && targetLayers == flashTargetLayers
        && layers == flashLayers && intermediate == flashIntermediate
    }
  }

  public static func matchesAttention<Value: BinaryInteger>(
    vocabulary: Value,
    heads: Value,
    kvHeads: Value?,
    headDim: Value?,
    window: Value?
  ) -> Bool {
    let attentionHeads = 32
    let cacheHeads = 8
    let headWidth = 128
    let context = 2_048
    guard let kvHeads, let headDim, let window else { return false }
    return vocabulary == Qwen35MoEDraft.vocabulary && heads == attentionHeads
      && kvHeads == cacheHeads && headDim == headWidth && window == context
  }

  public static func matchesSelector<Value: BinaryInteger>(
    mask: Value?,
    group: Value?,
    kernel: Value?,
    rank: Value?,
    topK: Value?
  ) -> Bool {
    let maskToken = 248_077
    let convolutionGroup = 16
    let kernelSize = 2
    let selectorRank = 256
    let candidates = 16
    guard let mask, let group, let kernel, let rank, let topK else { return false }
    return mask == maskToken && group == convolutionGroup && kernel == kernelSize
      && rank == selectorRank && topK == candidates
  }

  private enum Qwen36Capture: Int, CaseIterable {
    case layer01 = 1
    case layer06 = 6
    case layer11 = 11
    case layer16 = 16
    case layer22 = 22
    case layer27 = 27
    case layer32 = 32
    case layer37 = 37
  }

  private enum OrnithCapture: Int, CaseIterable {
    case layer01 = 1
    case layer07 = 7
    case layer14 = 14
    case layer20 = 20
    case layer26 = 26
    case layer32 = 32
    case layer39 = 39
    case layer45 = 45
  }

  private enum FlashNextCapture: Int, CaseIterable {
    case layer05 = 5
    case layer15 = 15
    case layer25 = 25
    case layer35 = 35
    case layer45 = 45
  }

  public func matchesCaptures<Value: BinaryInteger>(
    block: Value?, theta: Float?, captures: [Value]?
  ) -> Bool {
    let shortBlock = 8
    let longBlock = 16
    let flashTheta: Float = 10_000
    guard let block, let captures else { return false }
    switch self {
    case .moe(.qwen36):
      return block == shortBlock && theta == Qwen35MoEDraft.theta
        && captures.elementsEqual(Qwen36Capture.allCases) { $0 == $1.rawValue }
    case .moe(.ornith):
      return block == longBlock && theta == Qwen35MoEDraft.theta
        && captures.elementsEqual(OrnithCapture.allCases) { $0 == $1.rawValue }
    case .flashNext:
      return block == shortBlock && theta == flashTheta
        && captures.elementsEqual(FlashNextCapture.allCases) { $0 == $1.rawValue }
    }
  }
}
