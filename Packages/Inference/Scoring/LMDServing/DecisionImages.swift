//
//  DecisionImages.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import ImageIO
import MLX
import MLXLMCommon
import MLXVLM

/// The decision endpoints accept inline media only. Never resolve a user-supplied path or URL.
enum DecisionMediaData {
  static let maximumImageBytes = 52_428_800
  static let maximumAudioBytes = 16_777_216
  static let maximumVideoBytes = 209_715_200
  private static let sectionCount = 2
  private static let bytesPerGroup = 3
  private static let symbolsPerGroup = 4

  static func decode(_ url: String, kind: String, maximumBytes: Int) throws -> Data {
    try Task.checkCancellation()
    let parts = url.split(separator: ",", maxSplits: 1, omittingEmptySubsequences: false)
    guard parts.count == sectionCount, parts[0].hasPrefix("data:\(kind)/"),
      parts[0].hasSuffix(";base64"), parts[0].count > "data:\(kind)/;base64".count,
      parts[1].utf8.count <= ((maximumBytes + bytesPerGroup - 1) / bytesPerGroup) * symbolsPerGroup,
      let data = Data(base64Encoded: String(parts[1])), !data.isEmpty,
      data.count <= maximumBytes
    else {
      throw ScoringError("\(kind)s", "Provide a base64 \(kind) data URL within the upload limit.")
    }
    return data
  }
}

// MARK: - DecisionImages

struct DecisionImages {
  private static let thumbnailSize = 2_048
  private static let temporalSize = 2
  private static let channelCount = 3

  struct Patch {
    let pixels: MLXArray
    let grid: THW
    let count: Int
  }

  struct ContextLimit: Error {}

  let processed: LMInput.ProcessedImage?
  let counts: [Int]

  init(
    _ urls: [String],
    context: ModelContext,
    limit: Int,
    processing: UserInput.Processing? = nil
  ) throws {
    guard !urls.isEmpty else {
      processed = nil
      counts = []
      return
    }
    guard urls.count <= limit else { throw ContextLimit() }
    var pixels: [MLXArray] = []
    var grids: [THW] = []
    var lengths: [Int] = []
    var remaining = limit
    for url in urls {
      let data = try DecisionMediaData.decode(
        url, kind: "image", maximumBytes: DecisionMediaData.maximumImageBytes)
      let options: [CFString: NSNumber] = [
        kCGImageSourceCreateThumbnailFromImageAlways: NSNumber(value: true),
        kCGImageSourceCreateThumbnailWithTransform: NSNumber(value: true),
        kCGImageSourceThumbnailMaxPixelSize: NSNumber(value: Self.thumbnailSize),
      ]
      guard let source = CGImageSourceCreateWithData(data as CFData, nil),
        CGImageSourceGetStatus(source) == .statusComplete,
        let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
      else { throw ScoringError("images", "Provide a complete image.") }
      let patch = try Self.patches(
        [CIImage(cgImage: image)],
        context: context,
        processing: processing,
        field: "images",
        remaining: remaining)
      remaining -= patch.count
      pixels.append(patch.pixels)
      grids.append(patch.grid)
      lengths.append(patch.count)
    }
    processed = .init(pixels: concatenated(pixels), frames: grids)
    counts = lengths
  }

  static func patches(
    _ frames: [CIImage],
    context: ModelContext,
    processing: UserInput.Processing?,
    field: String,
    remaining: Int,
    remainingVideoTokens: Int? = nil
  ) throws -> Patch {
    try Task.checkCancellation()
    guard let model = context.model as? MLXVLM.Qwen35,
      let processor = context.processor as? Qwen3VLProcessor
    else {
      throw ScoringError(field, "Load a Qwen3.5 vision model with its image processor.")
    }
    let vision = model.config.visionConfiguration
    let merge = vision.spatialMergeSize
    let patch = vision.patchSize
    guard merge > 0, patch > 0, vision.temporalPatchSize == temporalSize,
      vision.inChannels == channelCount
    else {
      throw ScoringError(field, "Check the Qwen3.5 vision geometry.")
    }
    func prepare<T>(_ operation: () throws -> T) throws -> T {
      do {
        try Task.checkCancellation()
        return try operation()
      } catch {
        try Task.checkCancellation()
        throw ScoringError(
          field, "Cannot prepare the supplied media. \(error.localizedDescription)")
      }
    }
    let plan = try prepare {
      try processor.decisionMediaPlan(images: frames, processing: processing)
    }
    if let remainingVideoTokens, plan.tokenCount > remainingVideoTokens {
      throw ScoringError("videos", "Use at most 16,384 video tokens per request.")
    }
    guard plan.tokenCount <= remaining else { throw ContextLimit() }
    let (pixels, grid) = try prepare { try plan.materialize() }
    guard grid.t == 1, grid.h > 0, grid.w > 0, grid.h.isMultiple(of: merge),
      grid.w.isMultiple(of: merge),
      grid.h / merge * (grid.w / merge) == plan.tokenCount,
      pixels.shape == [grid.product, vision.inChannels * vision.temporalPatchSize * patch * patch]
    else { throw ScoringError(field, "The processor and model disagree on patch dimensions.") }
    try Task.checkCancellation()
    return Patch(pixels: pixels, grid: grid, count: plan.tokenCount)
  }

  func expand(_ tokens: [Int], imageTokenID: Int, limit: Int) throws -> [Int] {
    guard tokens.count <= limit else { throw ContextLimit() }
    guard !counts.isEmpty else { return tokens }
    guard tokens.count(where: { $0 == imageTokenID }) == counts.count else {
      throw ScoringError("images", "Use exactly one placeholder per supplied image.")
    }
    guard counts.reduce(0, +) <= limit - tokens.count + counts.count else { throw ContextLimit() }
    var expanded: [Int] = []
    var index = 0
    for token in tokens {
      if token == imageTokenID {
        expanded.append(contentsOf: repeatElement(token, count: counts[index]))
        index += 1
      } else {
        expanded.append(token)
      }
    }
    return expanded
  }
}

// MARK: - Qwen3VLProcessor

extension Qwen3VLProcessor {
  /// Count the tokens before rendering the image or video frames.
  struct DecisionMediaPlan {
    let processor: Qwen3VLProcessor
    let images: [CIImage]
    let size: CGSize
    let tokenCount: Int

    func materialize() throws -> (MLXArray, THW) {
      try processor.imagePatches(images, targetSize: size)
    }
  }

  func decisionMediaPlan(
    images: [CIImage], processing: UserInput.Processing?
  ) throws -> DecisionMediaPlan {
    let channels = 3
    let (factor, overflow) = config.patchSize.multipliedReportingOverflow(by: config.mergeSize)
    guard !overflow, config.patchSize > 0, config.mergeSize > 0,
      !images.isEmpty, images.count <= config.temporalPatchSize,
      config.imageMean.count == channels, config.imageStd.count == channels,
      let first = images.first,
      let height = Int(exactly: first.extent.height),
      let width = Int(exactly: first.extent.width),
      height > 0, width > 0, height <= Int(Int32.max), width <= Int(Int32.max)
    else {
      throw VLMError.imageProcessingFailure("Check the decision image and patch dimensions.")
    }
    let frames: [CIImage]
    let target: CGSize
    if images.count == 1, let minimum = processing?.minPixels, let maximum = processing?.maxPixels {
      guard minimum > 0, maximum >= minimum, factor <= maximum / factor else {
        throw VLMError.imageProcessingFailure("Check the decision image pixel limits.")
      }
      let (targetHeight, targetWidth) = try QwenVL.roundedTargetSize(
        height: height, width: width, factor: factor, minPixels: minimum, maxPixels: maximum)
      frames = images
      target = CGSize(width: targetWidth, height: targetHeight)
    } else {
      frames = images.map { MediaProcessing.apply($0, processing: processing) }
      target = try imageTargetSize(frames, processing: processing)
    }
    let rows = Int(target.height) / factor
    let columns = Int(target.width) / factor
    let (count, tooLarge) = rows.multipliedReportingOverflow(by: columns)
    guard !tooLarge, count > 0 else {
      throw VLMError.imageProcessingFailure("Check the decision image grid.")
    }
    return DecisionMediaPlan(processor: self, images: frames, size: target, tokenCount: count)
  }
}
