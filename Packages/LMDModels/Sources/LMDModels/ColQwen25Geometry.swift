//
//  ColQwen25Geometry.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import MLXVLM

public struct ColQwen25Geometry: Sendable {
  public let backbone: Qwen25VLConfiguration
  public let processor: Qwen25VLProcessorConfiguration
  public let embeddingWidth: Int

  public init(configuration: Data, preprocessor: Data) throws {
    let decoder = JSONDecoder.json5()
    let config = try decoder.decode(ColQwen25Configuration.self, from: configuration)
    let media = try decoder.decode(Qwen25VLProcessorConfiguration.self, from: preprocessor)
    try config.validate(processor: media)
    backbone = config.vlm
    processor = media
    embeddingWidth = config.dimension
  }
}

// MARK: - ColQwen25Configuration

private struct ColQwen25Configuration: Decodable {
  let modelType: String
  let vlm: Qwen25VLConfiguration
  let dimension: Int

  enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case vlm = "vlm_config"
    case dimension = "embedding_dim"
  }

  func validate(processor: Qwen25VLProcessorConfiguration) throws {
    let channels = 3
    let text = vlm.textConfiguration
    let vision = vlm.visionConfiguration
    guard modelType == "colqwen2_5", vlm.baseConfiguration.modelType == "qwen2_5_vl",
      dimension > 0, text.hiddenSize > 0, text.hiddenLayers > 0,
      text.attentionHeads > 0, text.kvHeads > 0,
      text.hiddenSize.isMultiple(of: text.attentionHeads),
      text.attentionHeads.isMultiple(of: text.kvHeads),
      text.intermediateSize > 0, text.vocabularySize > 0,
      text.vocabularySize == vlm.baseConfiguration.vocabularySize,
      text.maxPositionEmbeddings > 0, text.tieWordEmbeddings,
      vision.outHiddenSize == text.hiddenSize,
      vision.hiddenSize > 0, vision.numHeads > 0, vision.depth > 0,
      vision.hiddenSize.isMultiple(of: vision.numHeads),
      vision.intermediateSize > 0, vision.inChannels == channels, !vision.skipVision,
      vision.patchSize > 0, vision.spatialMergeSize > 0, vision.temporalPatchSize > 0,
      vision.patchSize == processor.patchSize, vision.spatialMergeSize == processor.mergeSize,
      vision.temporalPatchSize == processor.temporalPatchSize,
      processor.imageMean.count == channels, processor.imageStd.count == channels,
      processor.imageMean.allSatisfy(\.isFinite),
      processor.imageStd.allSatisfy({ $0.isFinite && $0 > 0 }),
      processor.minPixels > 0, processor.maxPixels >= processor.minPixels
    else {
      throw ModelFactoryError.invalidConfiguration("Check the converted ColQwen2.5 configuration.")
    }
    let (factor, overflow) = vision.patchSize.multipliedReportingOverflow(
      by: vision.spatialMergeSize)
    guard !overflow, vision.windowSize >= factor else {
      throw ModelFactoryError.invalidConfiguration("Check the ColQwen2.5 vision window.")
    }
    try vlm.validateModelConfiguration()
  }
}
