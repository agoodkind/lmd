//
//  DeepseekV41ImagePrompt.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//
//  SPDX-License-Identifier: MIT
//

import CoreImage
import Foundation
import MLX
import MLXVLM

struct DeepseekV41ImagePlan: Equatable {
  let width: Int
  let height: Int
  let patchRows: Int
  let patchColumns: Int
  let spanLength: Int
}

// MARK: - DeepseekV41PreparedImage

struct DeepseekV41PreparedImage {
  let plan: DeepseekV41ImagePlan
  let patches: MLXArray
}

// MARK: - DeepseekV41ImagePreprocessor

struct DeepseekV41ImagePreprocessor: Sendable {
  private let markerTokens = 2
  private let patch: Int
  private let merge: Int
  private let minimumPixels: Int
  private let maximumTokens: Int
  private let maximumAspectRatio: Double?
  var maximumImageTokens: Int { maximumTokens }

  init(
    geometry: DeepseekV41VisionGeometry,
    minimumPixels: Int,
    maximumTokens: Int,
    maximumAspectRatio: Double?
  ) throws {
    let minimum = 4
    let maximum = 16_384
    guard minimumPixels > 0, (minimum...maximum).contains(maximumTokens) else {
      throw VLMError.processing("Check the DeepSeek V4.1 image limits.")
    }
    if let maximumAspectRatio, !maximumAspectRatio.isFinite || maximumAspectRatio < 1 {
      throw VLMError.processing("The DeepSeek V4.1 image aspect limit must be at least one.")
    }
    patch = geometry.patchSize
    merge = geometry.merge
    self.minimumPixels = minimumPixels
    self.maximumTokens = maximumTokens
    self.maximumAspectRatio = maximumAspectRatio
  }

  func plan(width: Int, height: Int) throws -> DeepseekV41ImagePlan {
    guard width > 0, height > 0 else {
      throw VLMError.processing("Provide an image with positive dimensions.")
    }
    var targetWidth = Double(width)
    var targetHeight = Double(height)
    if let maximumAspectRatio {
      targetWidth = min(targetWidth, floor(targetHeight * maximumAspectRatio))
    }
    let area = targetWidth * targetHeight
    if area < Double(minimumPixels) {
      let scale = sqrt(Double(minimumPixels) / area)
      targetWidth = floor(targetWidth * scale)
      targetHeight = floor(targetHeight * scale)
    }
    let widthCells = ceil(targetWidth / Double(patch * merge))
    let heightCells = ceil(targetHeight / Double(patch * merge))
    let size: (width: Int, height: Int)
    if heightCells * (widthCells + 1) + Double(markerTokens) > Double(maximumTokens) {
      size = cappedSize(width: targetWidth, height: targetHeight)
    } else {
      size = (
        Int(ceil(targetWidth / Double(patch))) * patch,
        Int(ceil(targetHeight / Double(patch))) * patch
      )
    }
    return try planForPatches(rows: size.height / patch, columns: size.width / patch)
  }

  func planForPatches(rows patchRows: Int, columns patchColumns: Int) throws
    -> DeepseekV41ImagePlan
  {
    let maximumGridEdge = maximumTokens * merge
    guard (1...maximumGridEdge).contains(patchRows),
      (1...maximumGridEdge).contains(patchColumns)
    else {
      throw VLMError.processing("Check the DeepSeek V4.1 image patch grid dimensions.")
    }
    let outputRows = (patchRows - 1) / merge + 1
    let outputColumns = (patchColumns - 1) / merge + 1
    let spanLength = outputRows * (outputColumns + 1) + markerTokens
    guard spanLength <= maximumTokens else {
      throw VLMError.processing("The DeepSeek V4.1 image exceeds its token limit.")
    }
    return DeepseekV41ImagePlan(
      width: patchColumns * patch,
      height: patchRows * patch,
      patchRows: patchRows,
      patchColumns: patchColumns,
      spanLength: spanLength)
  }

  private func cappedSize(width: Double, height: Double) -> (Int, Int) {
    let ratio = height / width
    let usableTokens = maximumTokens - markerTokens
    let half = 0.5
    let columnAndNewline = 2
    let maxColumns = sqrt(Double(usableTokens) / ratio + half * half) - half
    let maxRows = maxColumns * ratio
    let cell = patch * merge
    if maxColumns < 1 { return (cell, usableTokens / columnAndNewline * cell) }
    if maxRows < 1 { return ((usableTokens - 1) * cell, cell) }
    let scale = min(
      floor(maxColumns) * Double(cell) / width,
      floor(maxRows) * Double(cell) / height)
    return (
      max(1, Int(floor(width * scale / Double(patch)))) * patch,
      max(1, Int(floor(height * scale / Double(patch)))) * patch
    )
  }

  func prepare(_ image: CIImage) throws -> DeepseekV41PreparedImage {
    let extent = image.extent.integral
    guard let width = Int(exactly: extent.width), let height = Int(exactly: extent.height) else {
      throw VLMError.processing("Provide finite DeepSeek V4.1 image dimensions.")
    }
    let plan = try plan(width: width, height: height)
    let bounds = CGRect(x: 0, y: 0, width: plan.width, height: plan.height)
    let content: CIImage
    if let maximumAspectRatio, Double(width) >= maximumAspectRatio * Double(height) {
      content = MediaProcessing.resampleBicubic(image, to: bounds.size)
    } else {
      let scale = min(Double(plan.width) / Double(width), Double(plan.height) / Double(height))
      let contentWidth = max(1, Int((Double(width) * scale).rounded(.toNearestOrEven)))
      let contentHeight = max(1, Int((Double(height) * scale).rounded(.toNearestOrEven)))
      let sides = 2.0
      let left = ((Double(plan.width - contentWidth)) / sides).rounded(.toNearestOrEven)
      let top = ((Double(plan.height - contentHeight)) / sides).rounded(.toNearestOrEven)
      let offset = CGAffineTransform(
        translationX: left, y: Double(plan.height - contentHeight) - top)
      let scaled = MediaProcessing.resampleBicubic(
        image, to: CGSize(width: contentWidth, height: contentHeight)
      )
      content = scaled.transformed(by: offset)
    }
    let neutral: CGFloat = 127
    let gray = neutral / CGFloat(UInt8.max)
    guard let rgb = CGColorSpace(name: CGColorSpace.sRGB),
      let background = CIColor(red: gray, green: gray, blue: gray, colorSpace: rgb)
    else {
      throw VLMError.processing("Cannot create the DeepSeek V4.1 image color space.")
    }
    let canvas = CIImage(color: background).cropped(to: bounds)
    let pixels = MediaProcessing.asMLXArray(
      content.composited(over: canvas).cropped(to: bounds), colorSpace: rgb)
    return DeepseekV41PreparedImage(plan: plan, patches: pack(pixels, using: plan))
  }

  private func pack(_ pixels: MLXArray, using plan: DeepseekV41ImagePlan) -> MLXArray {
    let scale = 2
    let channels = 3
    let pixelRow = 2
    let patchColumn = 3
    let pixelColumn = 4
    return (pixels * scale - 1)
      .reshaped(channels, plan.patchRows, patch, plan.patchColumns, patch)
      .transposed(1, patchColumn, 0, pixelRow, pixelColumn)
      .reshaped(-1, channels, patch, patch)
  }
}

// MARK: - DeepseekV41ImagePrompt

struct DeepseekV41ImagePrompt {
  let tokens: [Int]
  let spans: [Range<Int>]
  private let images: [DeepseekV41PreparedImage]

  init(tokens: [Int], imageToken: Int, images: [DeepseekV41PreparedImage]) throws {
    guard imageToken >= 0, tokens.count(where: { $0 == imageToken }) == images.count else {
      throw VLMError.processing("Match each DeepSeek V4.1 image marker to one image.")
    }
    var expanded = [Int]()
    var ranges = [Range<Int>]()
    for token in tokens {
      if token == imageToken {
        let length = images[ranges.count].plan.spanLength
        let start = expanded.count
        expanded.append(contentsOf: repeatElement(imageToken, count: length))
        ranges.append(start..<expanded.count)
      } else {
        expanded.append(token)
      }
    }
    self.tokens = expanded
    self.spans = ranges
    self.images = images
  }

  init(expanded tokens: [Int], imageToken: Int, images: [DeepseekV41PreparedImage]) throws {
    var ranges = [Range<Int>]()
    var cursor = 0
    for image in images {
      guard let start = tokens[cursor...].firstIndex(of: imageToken),
        image.plan.spanLength <= tokens.count - start
      else {
        throw VLMError.processing("Check the expanded DeepSeek V4.1 image markers.")
      }
      let end = start + image.plan.spanLength
      guard tokens[start..<end].allSatisfy({ $0 == imageToken }) else {
        throw VLMError.processing("Check the expanded DeepSeek V4.1 image span.")
      }
      ranges.append(start..<end)
      cursor = end
    }
    guard !tokens[cursor...].contains(imageToken) else {
      throw VLMError.processing("Provide one grid for each DeepSeek V4.1 image span.")
    }
    self.tokens = tokens
    self.spans = ranges
    self.images = images
  }

  /// Replace image marker rows in one unbatched language prompt.
  func insert(
    into embeddings: MLXArray, using vision: DeepseekV41VisionEmbedding
  ) throws -> MLXArray {
    let embeddingRank = 3
    guard embeddings.ndim == embeddingRank, embeddings.dim(0) == 1,
      embeddings.dim(1) == tokens.count
    else {
      throw VLMError.processing("Match DeepSeek V4.1 embeddings to the expanded prompt.")
    }
    if spans.isEmpty { return embeddings }
    var pieces = [MLXArray]()
    var cursor = 0
    for (span, image) in zip(spans, images) {
      let rows = try vision(
        image.patches, rows: image.plan.patchRows, columns: image.plan.patchColumns)
      guard rows.shape == [span.count, embeddings.dim(-1)] else {
        throw VLMError.processing("The DeepSeek V4.1 image span has the wrong shape.")
      }
      if cursor < span.lowerBound {
        pieces.append(embeddings[0..., cursor..<span.lowerBound, 0...])
      }
      pieces.append(rows.asType(embeddings.dtype).expandedDimensions(axis: 0))
      cursor = span.upperBound
    }
    if cursor < tokens.count { pieces.append(embeddings[0..., cursor..<tokens.count, 0...]) }
    return concatenated(pieces, axis: 1)
  }
}
