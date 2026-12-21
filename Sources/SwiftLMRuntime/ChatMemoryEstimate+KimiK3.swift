//
//  ChatMemoryEstimate+KimiK3.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels

private let log = AppLogger.logger(category: "KimiK3MemoryEstimate")

extension ChatMemoryEstimate {
  struct KimiK3: IndexedText {
    private enum Buffers {
      static let packedInputs: Int64 = 3
      static let conversionCopies: Int64 = 3
      static let feedForward: Int64 = 3
      static let recurrentInput: Int64 = 5
      static let decoder: Int64 = 6
      static let attentionValues: Int64 = 2
    }

    let geometry: KimiK3MemoryGeometry
    let bytes: Int64
    let uncertain: Bool

    var limit: Int { geometry.limit }
    var vocabulary: Int { geometry.vocabulary }

    init(_ metadata: Data, floatWeights: Bool) throws {
      let configuredGeometry = try KimiK3MemoryGeometry(configuration: metadata)
      geometry = configuredGeometry
      let precision = try indexedPrecision(metadata, floatWeights: floatWeights)
      bytes = precision.bytes
      uncertain = precision.uncertain
      log.debug("kimi.geometry layers=\(configuredGeometry.layers, privacy: .public)")
    }

    func cacheBytes(_ tokens: Int64, step _: Int64) throws -> Int64 {
      let cacheCapacity = try cacheRows(tokens, bits: Int(bytes * Limits.bitsPerByte))
      let attentionLayers = geometry.layers - geometry.recurrentLayers
      let latent = try product(attentionLayers, sum(geometry.latentWidth, geometry.positionalWidth))
      let index = try product(geometry.indexedLayers, geometry.indexWidth)
      let convolution = try product(
        Buffers.packedInputs,
        geometry.recurrentHeads,
        geometry.recurrentWidth,
        geometry.convolution - 1,
        bytes)
      let recurrent = try product(
        geometry.recurrentHeads,
        geometry.recurrentWidth,
        geometry.recurrentWidth,
        Limits.floatBytes)
      let perRecurrentLayer = try sum(convolution, recurrent)
      return try sum(
        product(cacheCapacity, sum(latent, index), bytes),
        product(geometry.recurrentLayers, perRecurrentLayer))
    }

    var generatedWeightBytes: Int64 {
      get throws {
        guard geometry.affine else { return 0 }
        // Fused affine MLA can dequantize before repacking the transposed key projection.
        return try product(
          Buffers.conversionCopies,
          geometry.layers - geometry.recurrentLayers,
          geometry.heads,
          geometry.latentWidth,
          sum(geometry.contentWidth, geometry.valueWidth),
          Limits.floatBytes)
      }
    }

    func workspace(tokens: Int64, rows: Int64) throws -> Int64 {
      let attentionLayers = geometry.layers - geometry.recurrentLayers
      let denseRows = try product(Buffers.feedForward, geometry.intermediateWidth)
      let expertRows = try product(
        Buffers.feedForward, geometry.expertIntermediateWidth, geometry.expertsPerToken)
      let sharedRows = try product(Buffers.feedForward, geometry.sharedIntermediateWidth)
      let recurrentRows = try product(
        Buffers.recurrentInput, geometry.recurrentHeads, geometry.recurrentWidth)
      let values = try product(Buffers.attentionValues, geometry.valueWidth)
      let attentionRows = try product(
        geometry.heads, sum(geometry.contentWidth, geometry.positionalWidth, values))
      let activation = try sum(
        product(Buffers.decoder, geometry.hidden), max(denseRows, expertRows), sharedRows)
      let transient = try sum(
        product(geometry.layers, activation),
        product(geometry.recurrentLayers, recurrentRows),
        product(attentionLayers, attentionRows),
        product(geometry.residualBlocks, geometry.hidden))
      let projected = try sum(geometry.contentWidth, geometry.valueWidth)
      let expanded = try product(
        attentionLayers, tokens, geometry.heads, projected, bytes)
      let indexQueries = try product(geometry.indexedLayers, geometry.indexHeads)
      let heads = try sum(product(attentionLayers, geometry.heads), indexQueries)
      let scores = try product(rows, tokens, heads, Limits.floatBytes)
      return try sum(
        product(rows, transient, bytes),
        expanded,
        scores,
        product(rows, Int64(vocabulary), Limits.floatBytes))
    }
  }
}
