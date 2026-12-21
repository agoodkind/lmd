//
//  FlintConfiguration+DFlash.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import Foundation

extension FlintConfiguration {
  // RecursiveSI/flint at 2a247be. The global attention layers omit rotary positions.
  private enum Released {
    static let hiddenSize = 2_048
    static let vocabularySize = 150_144
    static let layerCount = 49
    static let heads = 32
    static let kvHeads = 4
    static let headDim = 128
    static let maxPositionEmbeddings = 262_144
    static let experts = 256
    static let selected = 6
    static let expertWidth = 512
    static let sharedWidth = 1_024
    static let intermediateSize = 6_144
    static let denseLayers = [0, 1]
    static let window = 513
    static let theta: Float = 10_000
    static let epsilon: Float = 1e-6
    static let firstPeriodicFullLayer = 5
    static let fullLayerPeriod = 4
    static let noRoPE =
      denseLayers
      + Array(stride(from: firstPeriodicFullLayer, to: layerCount, by: fullLayerPeriod))
      + [layerCount - 1]
    static let beginOfText = 150_000
    static let endOfText = 150_001
    static let user = 150_003
    static let observation = 150_005
    static let developer = 150_018
    static let pad = endOfText
    static let eos = [endOfText, user, observation, developer]
    static let mask = 150_019
    static let firstCapture = 5
    static let secondCapture = 15
    static let thirdCapture = 26
    static let fourthCapture = 36
    static let fifthCapture = 46
    static let captureLayers = [
      firstCapture, secondCapture, thirdCapture, fourthCapture, fifthCapture,
    ]
    static let blockSize = 8
  }

  public var matchesReleasedDraft: Bool {
    modelType == "flint" && architectures == ["FlintForCausalLM"]
      && hiddenSize == Released.hiddenSize && vocabularySize == Released.vocabularySize
      && layerCount == Released.layerCount && heads == Released.heads
      && kvHeads == Released.kvHeads && headDim == Released.headDim
      && maxPositionEmbeddings == Released.maxPositionEmbeddings
      && experts == Released.experts && selected == Released.selected
      && expertWidth == Released.expertWidth && sharedWidth == Released.sharedWidth
      && intermediateSize == Released.intermediateSize
      && denseLayers.sorted() == Released.denseLayers && window == Released.window
      && theta == Released.theta && epsilon == Released.epsilon
      && noRoPE.sorted() == Released.noRoPE && bos == Released.beginOfText
      && pad == Released.pad && eos.sorted() == Released.eos
  }

  /// The released pair uses a trained block width and rotary frequency. Weight shapes
  /// alone cannot distinguish a different block width or frequency.
  public func acceptsDFlash2(mask: Int, layers: [Int], blockSize: Int, metadata: Data) throws
    -> Bool
  {
    guard !layers.isEmpty, layers == layers.sorted(), Set(layers).count == layers.count,
      layers.allSatisfy(layerTypes.indices.contains), (0..<vocabularySize).contains(mask),
      blockSize > 1, blockSize - 1 <= Int(Int32.max) - window
    else { return false }
    guard hiddenSize == Released.hiddenSize, vocabularySize == Released.vocabularySize,
      layerCount == Released.layerCount
    else { return true }
    guard matchesReleasedDraft, mask == Released.mask, layers == Released.captureLayers,
      blockSize == Released.blockSize
    else {
      return false
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let draft = try decoder.decode(FlintDraftLayout.self, from: metadata)
    return draft.matchesRelease
  }
}

// MARK: - FlintDraftLayout

// incoai/Flint-DFlash2 at 39b0a7f, in addition to the common noncausal DFlash2 validation.
private struct FlintDraftLayout: Decodable {
  private enum Released {
    static let theta: Float = 10_000
    static let layerCount = 5
    static let heads = 32
    static let kvHeads = 8
    static let headDim = 128
    static let intermediateSize = 6_144
    static let epsilon: Float = 1e-6
    static let maxPositionEmbeddings = 262_144
    static let slidingWindow = 2_048
    static let convGroupSize = 16
    static let selectorRank = 256
    static let selectorTopK = 16
  }

  struct Rotary: Decodable { let ropeTheta: Float }
  struct Features: Decodable {
    let convGroupSize: Int
    let selectorRank: Int
    let selectorTopK: Int
  }

  let ropeTheta: Float?
  let ropeParameters: Rotary?
  let maxPositionEmbeddings: Int
  let numHiddenLayers: Int
  let numAttentionHeads: Int
  let numKeyValueHeads: Int
  let headDim: Int
  let slidingWindow: Int
  let intermediateSize: Int
  let rmsNormEps: Float
  let dflashConfig: Features

  var matchesRelease: Bool {
    (ropeTheta ?? ropeParameters?.ropeTheta) == Released.theta
      && numHiddenLayers == Released.layerCount
      && numAttentionHeads == Released.heads
      && numKeyValueHeads == Released.kvHeads
      && headDim == Released.headDim
      && intermediateSize == Released.intermediateSize
      && rmsNormEps == Released.epsilon
      && maxPositionEmbeddings == Released.maxPositionEmbeddings
      && slidingWindow == Released.slidingWindow
      && dflashConfig.convGroupSize == Released.convGroupSize
      && dflashConfig.selectorRank == Released.selectorRank
      && dflashConfig.selectorTopK == Released.selectorTopK
  }
}
