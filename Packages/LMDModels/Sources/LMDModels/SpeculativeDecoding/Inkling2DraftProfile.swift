//
//  Inkling2DraftProfile.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import MLXVLM

/// Geometry shared by the serial DFlash2 loader and memory reservation.
public struct Inkling2DraftProfile: Decodable, Sendable {
  public static let draft = "incoai/Inkling-2-Mini-DFlash2"
  public static let maskLabel = "<|unused_200056|>"
  public let configuration: Inkling2Configuration
  public let visits: Int
  public let maximum: Int

  public init(from decoder: Decoder) throws {
    try self.init(Inkling2Configuration(from: decoder))
  }

  public init(_ configuration: Inkling2Configuration) throws {
    let text = configuration.textConfiguration
    let kernelSize = 4
    guard configuration.modelType == "inkling2_loop", let loop = text.loop,
      let limit = text.modelMaxLength, limit > 0, limit <= Int32.max,
      text.hiddenLayers > 0, text.hiddenLayers <= Int32.max,
      loop.coreStart > 0, loop.coreStart < loop.coreEnd, loop.coreEnd <= text.hiddenLayers,
      loop.passes > 1, loop.gateRank > 0, loop.isVariable != true,
      text.layersPerBlock > 0, loop.coreStart.isMultiple(of: text.layersPerBlock),
      loop.coreEnd.isMultiple(of: text.layersPerBlock),
      loop.passes <= (Int(Int32.max) - text.hiddenLayers) / loop.core.count
    else { throw ModelFactoryError.invalidConfiguration("Check the Inkling-2 loop and context.") }
    visits = text.hiddenLayers + (loop.passes - 1) * loop.core.count
    let dimensions = [
      text.vocabularySize, text.unpaddedVocabularySize, text.hiddenSize, text.headDim,
      text.kvHeads, text.attentionHeads, text.slidingKVHeads, text.slidingAttentionHeads,
      text.slidingHeadDim, text.slidingWindow, text.intermediateSize, text.relativeDim,
      text.relativeExtent, text.experts, text.expertsPerToken, text.logScalingFloor,
    ]
    guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
      text.unpaddedVocabularySize <= text.vocabularySize,
      text.attentionHeads.isMultiple(of: text.kvHeads),
      text.slidingAttentionHeads.isMultiple(of: text.slidingKVHeads),
      text.expertsPerToken <= text.experts, text.convolutionKernelSize == kernelSize,
      Set(text.localLayerIds).count == text.localLayerIds.count,
      text.localLayerIds.allSatisfy({ (0..<text.hiddenLayers).contains($0) }),
      text.finalLogitSoftcap.isFinite, text.finalLogitSoftcap > 0
    else { throw ModelFactoryError.invalidConfiguration("Check the Inkling-2 decoder dimensions.") }
    self.configuration = configuration
    maximum = limit
  }

  private enum Mini {
    static let hiddenSize = 2_304
    static let vocabularySize = 201_024
    static let unpaddedVocabularySize = 200_058
    static let hiddenLayers = 24
    static let attentionHeads = 24
    static let kvHeads = 8
    static let headDim = 128
    static let slidingAttentionHeads = 24
    static let slidingKVHeads = 8
    static let slidingHeadDim = 128
    static let slidingWindow = 1_024
    static let experts = 128
    static let expertsPerToken = 8
    static let intermediateSize = 1_152
    static let layersPerBlock = 6
    static let relativeDim = 16
    static let relativeExtent = 1_024
    static let logScalingFloor = 8_192
    static let logScalingAlpha: Float = 0.1
    static let rmsNormEps: Float = 1e-6
    static let qkClipThreshold: Float = 22.627416997969522
    static let relativeClipThreshold: Float = 8
    static let routeScale: Float = 8
    static let gateSoftcap: Float = 4
    static let upSoftcap: Float = 25
    static let loopCoreStart = 6
    static let loopCoreEnd = 18
    static let loopPasses = 3
    static let loopGateRank = 64
    static let maximum = 1_048_576
    static let visits = 48
    static let finalLogitSoftcap: Float = 30
    static let draftHeadDim = 128
    static let draftNumAttentionHeads = 32
    static let draftNumKeyValueHeads = 8
    static let draftNumHiddenLayers = 5
    static let draftIntermediateSize = 6_912
    static let draftSlidingWindow = 2_048
    static let draftRmsNormEps: Float = 1e-6
    static let selectorRank = 256
    static let convGroupSize = 16
    static let mask = 200_056
    static let block = 8
    static let topK = 16
    static let draftTheta: Float = 10_000
    static let firstVisit = 5
    static let secondVisit = 23
    static let thirdVisit = 41
    static let captures = [firstVisit, secondVisit, thirdVisit, visits]
  }

  public var matchesMini: Bool {
    let text = configuration.textConfiguration
    return text.hiddenSize == Mini.hiddenSize && text.vocabularySize == Mini.vocabularySize
      && text.unpaddedVocabularySize == Mini.unpaddedVocabularySize
      && text.hiddenLayers == Mini.hiddenLayers
      && text.attentionHeads == Mini.attentionHeads && text.kvHeads == Mini.kvHeads
      && text.headDim == Mini.headDim
      && text.slidingAttentionHeads == Mini.slidingAttentionHeads
      && text.slidingKVHeads == Mini.slidingKVHeads && text.slidingHeadDim == Mini.slidingHeadDim
      && text.slidingWindow == Mini.slidingWindow && text.experts == Mini.experts
      && text.expertsPerToken == Mini.expertsPerToken
      && text.intermediateSize == Mini.intermediateSize
      && text.layersPerBlock == Mini.layersPerBlock
      && text.relativeDim == Mini.relativeDim && text.relativeExtent == Mini.relativeExtent
      && text.logScalingFloor == Mini.logScalingFloor
      && text.logScalingAlpha == Mini.logScalingAlpha
      && text.rmsNormEps == Mini.rmsNormEps && text.qkClipThreshold == Mini.qkClipThreshold
      && text.relativeClipThreshold == Mini.relativeClipThreshold
      && text.routeScale == Mini.routeScale
      && text.gateSoftcap == Mini.gateSoftcap && text.upSoftcap == Mini.upSoftcap
      && text.loop?.coreStart == Mini.loopCoreStart && text.loop?.coreEnd == Mini.loopCoreEnd
      && text.loop?.passes == Mini.loopPasses
      && text.loop?.gateRank == Mini.loopGateRank && maximum == Mini.maximum
      && text.localLayerIds.sorted()
        == (0..<Mini.hiddenLayers).filter { !(($0 + 1).isMultiple(of: Mini.layersPerBlock)) }
      && visits == Mini.visits && text.finalLogitSoftcap == Mini.finalLogitSoftcap
  }

  /// Both loaders validate the common Qwen draft fields. The published Mini pair also
  /// fixes the projection geometry, attention window and rotary frequency.
  public func validateMiniDraft(_ data: Data) throws {
    guard matchesMini else { return }
    struct Geometry: Decodable {
      struct Rotary: Decodable { let ropeTheta: Float }
      struct Selector: Decodable {
        let selectorRank: Int
        let convGroupSize: Int
      }

      let headDim: Int
      let numAttentionHeads: Int
      let numKeyValueHeads: Int
      let numHiddenLayers: Int
      let intermediateSize: Int
      let maxPositionEmbeddings: Int
      let slidingWindow: Int
      let rmsNormEps: Float
      let ropeParameters: Rotary?
      let ropeTheta: Float?
      let dflashConfig: Selector
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let geometry = try decoder.decode(Geometry.self, from: data)
    guard geometry.headDim == Mini.draftHeadDim,
      geometry.numAttentionHeads == Mini.draftNumAttentionHeads,
      geometry.numKeyValueHeads == Mini.draftNumKeyValueHeads,
      geometry.numHiddenLayers == Mini.draftNumHiddenLayers,
      geometry.intermediateSize == Mini.draftIntermediateSize,
      geometry.maxPositionEmbeddings == maximum, geometry.slidingWindow == Mini.draftSlidingWindow,
      geometry.rmsNormEps == Mini.draftRmsNormEps,
      (geometry.ropeTheta ?? geometry.ropeParameters?.ropeTheta) == Mini.draftTheta,
      geometry.dflashConfig.selectorRank == Mini.selectorRank,
      geometry.dflashConfig.convGroupSize == Mini.convGroupSize
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Inkling-2-Mini DFlash2 draft geometry.")
    }
  }

  public func accepts(mask: Int, captures: [Int], topK: Int, cap: Float, block: Int) -> Bool {
    let text = configuration.textConfiguration
    let minimumBlock = 2
    guard (0..<text.unpaddedVocabularySize).contains(mask),
      (1...text.unpaddedVocabularySize).contains(topK),
      (minimumBlock...Inkling2.maximumSpeculativeRewind).contains(block),
      text.slidingWindow <= Int(Int32.max) - block, cap == text.finalLogitSoftcap,
      captures.last == visits, captures == captures.sorted(),
      Set(captures).count == captures.count,
      captures.allSatisfy({ (0...visits).contains($0) })
    else { return false }
    if text.hiddenSize == Mini.hiddenSize, text.vocabularySize == Mini.vocabularySize {
      return matchesMini && mask == Mini.mask && captures == Mini.captures
        && block == Mini.block && topK == Mini.topK
    }
    return true
  }
}
