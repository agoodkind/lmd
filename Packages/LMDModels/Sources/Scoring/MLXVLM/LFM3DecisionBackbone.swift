//
//  LFM3DecisionBackbone.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// D1 reads the same weights as LFM3-VL. Its prompt and answer positions differ from chat.
public final class LFM3DecisionBackbone: Module {
  private let base: LFM3VL
  private let image: LFM3VLProcessorConfiguration.Image

  public var text: LFM3Configuration { base.config.text }
  public var decoder: LFM3ModelInner { base.languageModel.model }
  public var imageID: Int { base.config.imageToken }
  public var videoID: Int { base.config.videoToken }

  public init(context: ModelContext) throws {
    guard let model = context.model as? LFM3VL,
      let processor = context.processor as? LFM3VLProcessor
    else {
      throw VLMError.processing("D1 requires an LFM3-VL model and processor.")
    }
    let colorChannels = 3
    let vision = model.config.vision
    let settings = processor.config.image
    guard settings.patchSize == vision.patchSize, settings.mergeSize == vision.mergeSize,
      settings.temporalPatchSize == vision.temporalPatchSize, vision.channels == colorChannels,
      settings.patchSize <= Int.max / settings.mergeSize,
      settings.mean.count == colorChannels, settings.std.count == colorChannels,
      settings.mean.allSatisfy(\.isFinite),
      settings.std.allSatisfy({ $0.isFinite && $0 > 0 }),
      settings.size.shortest > 0, settings.size.longest >= settings.size.shortest
    else {
      throw VLMError.processing("Check the LFM3-VL image processor against the vision tower.")
    }
    base = model
    image = settings
    super.init()
  }

  public struct Scale: Sendable {
    public let patch: Int
    public let temporal: Int
    public let merge: Int
  }

  public var scale: Scale {
    Scale(patch: image.patchSize, temporal: image.temporalPatchSize, merge: image.mergeSize)
  }

  public var normalization: (mean: [CGFloat], std: [CGFloat]) { (image.mean, image.std) }

  public func targetSize(width: Int, height: Int) throws -> (Int, Int) {
    try LFM3VLProcessor.targetSize(
      height: height,
      width: width,
      factor: image.patchSize * image.mergeSize,
      minPixels: image.size.shortest,
      maxPixels: image.size.longest
    )
  }

  public func features(_ pixels: MLXArray, grid: THW) throws -> MLXArray {
    try base.visualFeatures(pixels, frames: [grid])
  }
}
