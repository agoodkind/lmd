//
//  InferenceQuality.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceQuality")

enum InferenceQuality {
  static func cosineSimilarity(_ first: [Double], _ second: [Double]) throws -> Double {
    guard !first.isEmpty, first.count == second.count else {
      throw InferenceFailure(
        "Cosine similarity requires equal nonempty vectors, received \(first.count) and \(second.count)."
      )
    }
    let dot = zip(first, second).reduce(0.0) { $0 + $1.0 * $1.1 }
    let firstNorm = first.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
    let secondNorm = second.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
    guard firstNorm > 0, secondNorm > 0 else {
      log.error("cosine.zero_norm dimensions=\(first.count, privacy: .public)")
      throw InferenceFailure("Cosine similarity requires nonzero vectors.")
    }
    return dot / (firstNorm * secondNorm)
  }

  static func maximumAbsoluteDifference(_ first: [Double], _ second: [Double]) throws -> Double {
    guard first.count == second.count else {
      throw InferenceFailure(
        "Cannot compare vectors of \(first.count) and \(second.count) elements.")
    }
    return zip(first, second).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
  }
}
