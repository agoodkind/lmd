//
//  ServerPenalties.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

/// Repetition uses the entire prompt and output. Additive penalties count only generated tokens.
public final class ServerPenalties: ServerPenaltyProcessor {
  private let repetition: Float
  private let presence: Float
  private let frequency: Float
  private var promptIDs: MLXArray?
  private var seenInPrompt: MLXArray?
  private var counts: MLXArray?
  private var pending: [MLXArray] = []

  public init(repetition: Float, presence: Float, frequency: Float) {
    self.repetition = repetition
    self.presence = presence
    self.frequency = frequency
  }

  public func prompt(_ prompt: MLXArray) {
    promptIDs = repetition == 1 ? nil : prompt.flattened()
    seenInPrompt = nil
    counts = nil
    pending = []
  }

  @discardableResult
  public func prepare(vocabularySize size: Int) -> MLXArray {
    if let ids = promptIDs {
      // Media placeholders may fall outside the output vocabulary.
      let valid = MLX.where((ids .>= 0) .&& (ids .< size), ids, MLXArray(Int32(size)))
      let empty = MLXArray.zeros([size + 1], type: Int32.self)
      let hits = empty.at[valid.asType(.int32)].add(1)
      seenInPrompt = (hits[..<size] .> 0)
      promptIDs = nil
    }
    var histogram = counts ?? MLXArray.zeros([size], type: Float.self)
    if !pending.isEmpty {
      let ids = concatenated(pending).asType(.int32)
      histogram = histogram.at[ids].add(MLXArray.ones([ids.size], type: Float.self))
      pending = []
    }
    counts = histogram
    return histogram
  }

  public func process(logits: MLXArray) -> MLXArray {
    let histogram = prepare(vocabularySize: logits.dim(-1))
    let generated = histogram .> 0
    var result = logits
    if repetition != 1 {
      let seen = seenInPrompt.map { $0 .|| generated } ?? generated
      let adjusted = MLX.where(logits .< 0, logits * repetition, logits / repetition)
      result = MLX.where(seen, adjusted, logits)
    }
    if presence != 0 { result = MLX.subtract(result, generated.asType(.float32) * presence) }
    if frequency != 0 { result = MLX.subtract(result, histogram * frequency) }
    return result
  }

  public func didSample(token: MLXArray) {
    // Verification can commit a proposal before the original processor sees logits.
    if let counts {
      self.counts = counts.at[token.flattened().asType(.int32)].add(1)
    } else {
      pending.append(token.flattened())
    }
  }

  public func copy() -> Self {
    let other = Self(repetition: repetition, presence: presence, frequency: frequency)
    other.promptIDs = promptIDs
    other.seenInPrompt = seenInPrompt
    other.counts = counts
    other.pending = pending
    return other
  }
}
