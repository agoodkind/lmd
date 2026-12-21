//
//  KimiK3MemoryGeometry.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

/// The text checkpoint dimensions used to budget Kimi K3 execution.
public struct KimiK3MemoryGeometry: Sendable {
  public let limit: Int
  public let vocabulary: Int
  public let hidden: Int64
  public let layers: Int64
  public let recurrentLayers: Int64
  public let recurrentHeads: Int64
  public let recurrentWidth: Int64
  public let convolution: Int64
  public let heads: Int64
  public let latentWidth: Int64
  public let positionalWidth: Int64
  public let contentWidth: Int64
  public let valueWidth: Int64
  public let indexedLayers: Int64
  public let indexWidth: Int64
  public let indexHeads: Int64
  public let intermediateWidth: Int64
  public let expertIntermediateWidth: Int64
  public let expertsPerToken: Int64
  public let sharedIntermediateWidth: Int64
  public let residualBlocks: Int64
  public let affine: Bool

  public init(configuration data: Data) throws {
    let (config, quantized) = try KimiK3TextModel.checkedConfiguration(data)
    _ = try config.delta.projectionWidth(hidden: config.hidden, epsilon: config.epsilon)
    try config.latent.validateGeometry()
    limit = config.maximumContext
    vocabulary = config.vocabulary
    hidden = Int64(config.hidden)
    layers = Int64(config.layers)
    recurrentLayers = Int64(config.recurrentLayers.count)
    recurrentHeads = Int64(config.delta.heads)
    recurrentWidth = Int64(config.delta.dimension)
    convolution = Int64(config.delta.kernel)
    heads = Int64(config.latent.heads)
    latentWidth = Int64(config.latent.kvRank)
    positionalWidth = Int64(config.latent.positionWidth)
    contentWidth = Int64(config.latent.contentWidth)
    valueWidth = Int64(config.latent.valueWidth)
    indexedLayers = Int64(config.sparseIndexer?.layers.count ?? 0)
    indexWidth = Int64(config.sparseIndexer?.width ?? 0)
    indexHeads = Int64(config.sparseIndexer?.heads ?? 0)
    intermediateWidth = Int64(config.intermediate)
    expertIntermediateWidth = Int64(config.expertLayout?.intermediate ?? 0)
    expertsPerToken = Int64(config.expertLayout?.perToken ?? 0)
    sharedIntermediateWidth = Int64(config.expertLayout?.sharedWidth ?? 0)
    residualBlocks = Int64(config.residualBlockSize.map { (config.layers - 1) / $0 + 1 } ?? 0)
    affine = quantized
  }
}
