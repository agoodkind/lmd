//
//  TurboQuantCentroids.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import os

/// Keys and values share one codebook for each dimension and bit width.
public final class TurboQuantCentroids: Sendable {
  public typealias Generator = @Sendable (Int, Int) -> [Float]

  private let table: OSAllocatedUnfairLock<[Int: [Int: [Float]]]>
  private let generate: Generator

  public init(_ precomputed: [Int: [Int: [Float]]], generate: @escaping Generator) {
    table = OSAllocatedUnfairLock(initialState: precomputed)
    self.generate = generate
  }

  public func values(dimension: Int, bits: Int) -> [Float] {
    table.withLock { entries in
      if let cached = entries[dimension]?[bits] { return cached }
      let values = generate(dimension, bits)
      entries[dimension, default: [:]][bits] = values
      return values
    }
  }

  // The grid visits values in ascending order. A tie keeps the lower index.
  @inlinable
  public static func nearestIndex(
    to value: Float,
    in centroids: [Float],
    startingAt index: Int
  ) -> Int {
    var nearest = index
    while nearest + 1 < centroids.count,
      abs(value - centroids[nearest + 1]) < abs(value - centroids[nearest])
    {
      nearest += 1
    }
    return nearest
  }
}
