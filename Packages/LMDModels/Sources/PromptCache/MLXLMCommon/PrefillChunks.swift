//
//  PrefillChunks.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX

public struct PrefillChunks: Sendable {
  private let total: Int
  private let reserving: Int
  private let chunkLength: Int?
  private let checksCancellation: Bool
  private let progress: (@Sendable (Int, Int) -> Void)?
  public private(set) var processed = 0

  package init(
    _ parameters: PrefillParameters,
    total: Int,
    reserving: Int,
    defaultStepSize: Int = PrefillParameters.defaultStepSize,
    maximumStepSize: Int? = nil
  ) {
    self.total = total
    self.reserving = reserving
    self.chunkLength = parameters.chunkLength(
      forChunking: total - reserving,
      defaultStepSize: defaultStepSize,
      maximumStepSize: maximumStepSize
    )
    self.checksCancellation = parameters.checksCancellation
    self.progress = parameters.progress
  }

  public var hasNext: Bool { chunkLength != nil && total - processed > reserving }

  package mutating func advance(_ body: (Range<Int>) throws -> Void) throws {
    guard hasNext, let chunkLength else { return }
    if checksCancellation { try Task.checkCancellation() }
    try autoreleasepool {
      let length = min(chunkLength, total - processed - min(reserving, 1))
      try body(processed..<processed + length)
      processed += length
      progress?(processed, total)
      Memory.clearCache()
    }
  }
}
