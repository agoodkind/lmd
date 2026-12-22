//
//  LogitSampler+Verification.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLX

public struct VerifiedDraft {
  public let accepted: Int
  public let next: MLXArray
  let processed: MLXArray
}

// MARK: - LogitSampler

extension LogitSampler {
  private var verificationSampler: LogitSampler {
    (self as? SuppressTokensSampler)?.base ?? self
  }

  private func verificationScores(_ logits: MLXArray) -> MLXArray {
    let scores = (self as? SuppressTokensSampler)?.suppressor.process(logits: logits) ?? logits
    if let sampler = verificationSampler as? TopPSampler {
      return sampler.filtered(LogProbabilityDistribution(logits: scores).values)
    }
    return scores
  }

  /// The verifier needs the filtered scores that produced each proposal.
  public func sampleForVerification(_ logits: inout MLXArray) -> MLXArray {
    logits = verificationScores(logits)
    let sampler = verificationSampler
    if let filtered = sampler as? TopPSampler { return filtered.draw(logits) }
    return sampler.sample(logits: logits)
  }

  /// A verifier row predicts the next token after the preceding draft tokens.
  public func verify(
    logits: MLXArray,
    start: Int,
    draft: (tokens: [MLXArray], scores: [MLXArray]),
    processor: inout LogitProcessor?,
    pending: inout [Int]
  ) -> VerifiedDraft {
    let proposals = draft.tokens
    let count = proposals.count
    let rows: MLXArray
    _ = (processor as? any ServerPenaltyProcessor)?.prepare(vocabularySize: logits.dim(-1))
    if var history = processor?.copy() {
      var processed = [MLXArray]()
      for index in 0...count {
        let row = logits[0..., start + index, 0...]
        processed.append(history.process(logits: row))
        if index < count { history.didSample(token: proposals[index]) }
      }
      rows = concatenated(processed)
    } else {
      rows = logits[0..., start..., 0...].squeezed(axis: 0)
    }

    let candidates = concatenated(proposals)
    let verification = DraftVerification(
      rows: rows,
      candidates: candidates,
      draftScores: draft.scores
    )
    let (accepted, next) = verification.verify(
      sampling: verificationRandomness,
      scores: verificationScores,
      sample: sample(logits:)
    )

    if accepted > 0 {
      pending.append(contentsOf: candidates[..<accepted].asArray(Int.self))
      for proposal in proposals.prefix(accepted) { processor?.didSample(token: proposal) }
    }
    processor?.didSample(token: next)
    pending.append(next.item(Int.self))
    return VerifiedDraft(accepted: accepted, next: next, processed: rows)
  }

  private var verificationRandomness: (state: MLXRandom.RandomState, scale: MLXArray)? {
    switch verificationSampler {
    case let sampler as TopPSampler: return (sampler.randomState, sampler.drawScale)
    case let sampler as CategoricalSampler: return (sampler.randomState, 1 / sampler.temp)
    default: return nil
    }
  }
}
