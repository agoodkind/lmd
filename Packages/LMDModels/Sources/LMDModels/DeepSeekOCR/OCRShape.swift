//
//  OCRShape.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

enum OCRShape {
  static let stride = 64
  static let samWindow = 14
  static let maximumNeck = 256
  static let imageToken = 128_815
  static let firstContentID = 2
  static let affineBits = 4
  static let quantizationGroup = 64
  static let maximumPage = 1_024
  static let samPatchSize = 16
  static let samDepth = 12
  static let samHeads = 12
  static let samOutputWidth = 1_024
  static let maximumSAMWidth = 768
  static let encoderHeads = 14
  static let firstCropCount = 2
  static let downsampleWidth = 512
  static let clipWidth = 1_024
  static let clipHeads = 16
  static let clipDepth = 24
  static let maximumLayers = 24
  static let clipPatchSize = 14
  static let featureCount = 2
  static let downsampleRatio = 4
  static let requestMiB = 8
  static let kibibyte = 1_024
  static let bytesPerScalar = 4
  static let promptLength = 32_768
  static let bicubic = 3
  static let byteScale = 255.0
  static let rescaleTolerance = 1e-9
  static let background = 127
  static let fixtureTiles = 2
  static let tileSize = 640
  static let maximumTiles = 32
  static let fixturePage = 128
  static let fixtureTileSize = 64
  static let halves = 2.0
  static let defaultTiles = 9
  static let imageRank = 4
  static let widthAxis = 2
  static let channelAxis = 3
  static let channels = 3
  static let tokenRank = 2
  static let expertRank = 3
  static let valuesPerWord = 8
  static let scoreBlocks = 8
  static let keyValueHeads = 2
  static let intermediateWidth = 4_864
  static let epsilon: Float = 1e-6
  static let ropeBase: Float = 1_000_000
  static let specialTokens = 2
  static let encoderWidth = 896
  static let pair = 2
  static let downsampleStages = 2
  static let sequenceRank = 3
  static let halfPixel: Float = 0.5
  static let projectionCount = 3
  static let valueIndex = 2
  static let kernel = 3
  static let sequenceAxis = 2
  static let hiddenExpansion = 4
  static let downsampleStride = 2
  static let geluScale = 1.702
  static let clipEpsilon: Float = 1e-5
  static let midpoint = 0.5
  static let matrixRank = 2
  private static let fourthAxis = 4
  private static let fifthAxis = 5
  static let channelsFirst = [0, channelAxis, 1, widthAxis]
  static let channelsLast = [0, widthAxis, channelAxis, 1]
  static let headsFirst = [0, widthAxis, 1, channelAxis]
  static let tileRows = [0, widthAxis, 1, channelAxis, fourthAxis]
  static let windowRows = [0, 1, channelAxis, widthAxis, fourthAxis, fifthAxis]
  static let projectionFirst = [widthAxis, 0, channelAxis, 1, fourthAxis]
  static let normalization = (CGFloat(midpoint), CGFloat(midpoint), CGFloat(midpoint))
}

// MARK: - OCRFlag

struct OCRFlag: Decodable {
  let value: Bool

  init(from decoder: Decoder) throws {
    value = try decoder.singleValueContainer().decode(Bool.self)
  }
}
