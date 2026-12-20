//
//  DFlashSampling.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashSampling")

/// The draft proposes deterministic tokens. A proposal survives only if the independently
/// sampled target token agrees. The first mismatch becomes the next verified anchor.
struct DFlashSampling {
  let sampler: (any LogitSampler)?
  var processor: (any LogitProcessor)?
  let mask: MLXArray?

  init(parameters: GenerateParameters?, prompt: MLXArray, mask: MLXArray?) {
    self.mask = mask
    processor = parameters?.processor()
    processor?.prompt(prompt)
    if let parameters, parameters.temperature != 0 || processor != nil {
      sampler = parameters.sampler()
    } else {
      sampler = nil
    }
  }

  mutating func draw(_ logits: MLXArray) -> MLXArray {
    guard let sampler else {
      return DFlashRuntime.greedyTokensWithMask(logits: logits, suppressTokenMask: mask)
    }
    var scores = processor?.process(logits: logits) ?? logits
    if let mask { scores = MLX.where(mask, -Float.infinity, scores) }
    let token = sampler.sample(logits: scores)
    processor?.didSample(token: token)
    return token.asType(.uint32).reshaped(-1)
  }

  mutating func verify(
    logits: MLXArray, ids: MLXArray, remaining: Int, stops: Set<Int>
  ) -> (accepted: Int, next: MLXArray?) {
    if sampler == nil {
      let posterior = draw(logits[0])
      if DFlashDumper.isEnabled {
        DFlashDumper.save("swift_cycle_posterior", posterior)
        DFlashDumper.saveInt("swift_cycle_verifyIDs", ids)
      }
      let match = DFlashRuntime.matchAcceptanceLength(
        draftedTokens: ids[1...], posteriorTokens: posterior[..<(ids.size - 1)])
      let accepted = match.item(Int.self)
      let next = posterior[accepted..<(accepted + 1)]
      eval(next)
      return (accepted, next)
    }
    let proposals = ids.asArray(Int.self)
    var accepted = 0
    for position in 0..<min(remaining, proposals.count) {
      let token = draw(logits[0..., position, 0...])
      let id = token.item(Int.self)
      if stops.contains(id) { return (accepted, nil) }
      guard position + 1 < proposals.count, proposals[position + 1] == id else {
        return (accepted, token)
      }
      accepted += 1
    }
    return (accepted, nil)
  }
}
