//
//  DraftVerification.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX

public struct DraftVerification {
  private let rows: MLXArray
  private let candidates: MLXArray
  private let draftScores: [MLXArray]

  public init(rows: MLXArray, candidates: MLXArray, draftScores: [MLXArray]) {
    self.rows = rows
    self.candidates = candidates
    self.draftScores = draftScores
  }

  /// Compare each proposed token with its target row. A full match earns one more sample.
  public func verify(
    sampling: (state: MLXRandom.RandomState, scale: MLXArray)?,
    scores: (MLXArray) -> MLXArray,
    sample: (MLXArray) -> MLXArray
  ) -> (accepted: Int, next: MLXArray) {
    let count = candidates.dim(0)
    guard let sampling else {
      let greedy = sample(rows)
      let mismatch = greedy[..<count] .!= candidates
      let accepted = mismatch.asArray(Bool.self).firstIndex(of: true) ?? count
      return (accepted, greedy[accepted...accepted])
    }

    let filtered = scores(rows[..<count])
    let target = MLX.softmax((filtered * sampling.scale).asType(.float32), axis: -1)
    let draft = MLX.softmax(
      (concatenated(draftScores) * sampling.scale).asType(.float32), axis: -1)
    let indices = candidates[0..., .newAxis]
    let targetMass = takeAlong(target, indices, axis: -1)
    let draftMass = takeAlong(draft, indices, axis: -1)
    let draws = MLXRandom.uniform(Float(0)..<1, [count, 1], key: sampling.state)
    let rejected = logicalAnd(draftMass .> targetMass, draws * draftMass .>= targetMass)
    guard let accepted = rejected.asArray(Bool.self).firstIndex(of: true) else {
      return (count, sample(rows[count...]))
    }

    // Draw from the remaining probability mass at the first rejected token.
    let row = accepted...accepted
    let residual = MLX.maximum(target[row] - draft[row], MLXArray(0.0))
    return (accepted, MLXRandom.categorical(MLX.log(residual), key: sampling.state))
  }
}
