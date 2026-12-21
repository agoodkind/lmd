//
//  GGUFHybridDimensions.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

public protocol GGUFHybridDimensions: Sendable {
  var hiddenSize: Int { get }
  var tieWordEmbeddings: Bool { get }
  var linearNumValueHeads: Int { get }
  var linearNumKeyHeads: Int { get }
  var linearKeyHeadDim: Int { get }
  var linearValueHeadDim: Int { get }
  var linearConvKernelDim: Int { get }
  var numExperts: Int { get }
  var moeIntermediateSize: Int { get }
  var sharedExpertIntermediateSize: Int { get }
}

// MARK: - GGUFQwen4Dimensions

public protocol GGUFQwen4Dimensions: GGUFHybridDimensions {
  var vocabSize: Int { get }
  var layerTypes: [String] { get }
  var headDim: Int { get }
  var numAttentionHeads: Int { get }
  var numKeyValueHeads: Int { get }
  var indexerHeadDim: Int { get }
  var indexerNHeads: Int { get }
  var hcCount: Int { get }
  var hcLowrank: Int { get }
  var width: Int { get }
  var pleLayerIds: [Int] { get }
  var pleConvKernelSize: Int { get }
  var ngramSize: Int { get }
}

// MARK: - GGUFQwen35Dimensions

public protocol GGUFQwen35Dimensions: GGUFHybridDimensions {
  var vocabularySize: Int { get }
  var resolvedLayerTypes: [String] { get }
  var hiddenLayers: Int { get }
  var headDim: Int? { get }
  var attentionHeads: Int { get }
  var kvHeads: Int { get }
  var mtpNumHiddenLayers: Int { get }
  var intermediateSize: Int { get }
}
