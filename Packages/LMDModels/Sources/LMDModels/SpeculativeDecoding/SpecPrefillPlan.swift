//
//  SpecPrefillPlan.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

struct SpecPrefillSelectionError: LocalizedError {
  let message: String
  var errorDescription: String? { message }

  init(_ message: String) { self.message = message }
}

// MARK: - SpecPrefillPlan

/// All ranges use positions in the original prompt, including the cached prefix.
public struct SpecPrefillPlan: Sendable {
  private static let threshold = 8_192
  private static let keepFraction = 0.2
  private static let chunkWidth = 32
  private static let tailChunks = 16
  private let protectedRange: Range<Int>
  public let scoreRange: Range<Int>
  public let kickoffIndex: Int

  /// Return nil when the conversation suffix fits the ordinary prefill threshold.
  public init?(
    promptCount: Int, cachedCount: Int = 0, protectedPrefixCount: Int = 0
  ) throws {
    guard promptCount >= 0, promptCount <= Int32.max,
      (0...promptCount).contains(cachedCount),
      (0...promptCount).contains(protectedPrefixCount)
    else {
      throw SpecPrefillSelectionError("Check the prompt length and both prefix lengths.")
    }
    let start = max(cachedCount, protectedPrefixCount)
    guard promptCount - start > Self.threshold else { return nil }
    self.protectedRange = cachedCount..<start
    self.scoreRange = start..<promptCount
    self.kickoffIndex = promptCount - 1
  }

  /// Keep the highest-scoring chunks and the final 16 chunks, including any partial chunk.
  /// The decoder consumes the final prompt token separately to predict the first reply token.
  public func runs(importance: [Float]) throws -> [Range<Int>] {
    try Task.checkCancellation()
    guard importance.count == scoreRange.count,
      importance.allSatisfy({ $0.isFinite && $0 >= 0 })
    else {
      throw SpecPrefillSelectionError(
        "Provide one finite nonnegative score per conversation token.")
    }

    let width = Self.chunkWidth
    let chunks = (scoreRange.count + width - 1) / width
    let tail = min(Self.tailChunks, chunks)
    let ranked = chunks - tail
    let keep = max(1, Int(ceil(Self.keepFraction * Double(chunks))))
    let budget = max(0, keep - tail)
    var result: [Range<Int>] = []
    func retain(_ start: Int, _ upperBound: Int) {
      let end = min(upperBound, kickoffIndex)
      guard start < end else { return }
      if let last = result.last, start <= last.upperBound {
        result[result.count - 1] = last.lowerBound..<max(end, last.upperBound)
      } else {
        result.append(start..<end)
      }
    }

    retain(protectedRange.lowerBound, protectedRange.upperBound)
    if budget > 0 {
      // All ranked chunks have equal width. The partial final chunk always belongs to the tail.
      var scores = [(index: Int, total: Double)]()
      scores.reserveCapacity(ranked)
      for index in 0..<ranked {
        let start = index * width
        let sum = importance[start..<start + width].reduce(0.0) { $0 + Double($1) }
        scores.append((index, sum))
      }
      try Task.checkCancellation()
      scores.sort { left, right in
        left.total == right.total ? left.index < right.index : left.total > right.total
      }
      for index in scores.prefix(budget).map(\.index).sorted() {
        let start = scoreRange.lowerBound + index * width
        retain(start, start + width)
      }
    }
    retain(scoreRange.lowerBound + ranked * width, kickoffIndex)
    return result
  }
}
