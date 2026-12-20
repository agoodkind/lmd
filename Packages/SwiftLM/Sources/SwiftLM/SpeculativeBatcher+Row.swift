//
//  SpeculativeBatcher+Row.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "SpeculativeBatcherRow")

extension SpeculativeBatcher {
  // Only the model container mutates generation state. The stream consumer
  // can cancel from another executor, so cancellation uses a separate lock.
  final class Row: @unchecked Sendable {
    let permit: BatchPermit?
    var target: [KVCache]
    let draft: [KVCache]
    private let prompt: [Int]
    private let limit: Int
    private let sampler: any LogitSampler
    let draftSampler: any LogitSampler
    private let progress: (@Sendable (Int, Int) -> Void)?
    private let didVerify: (@Sendable (SpeculativeDecodingTelemetry) -> Void)?
    private let stops: Set<Int>
    private let output: AsyncStream<Generation>.Continuation
    private let start = Date()
    private let lock = NSLock()
    private var cancellationRequested = false
    private var ready: Date?
    private var cursor = 0
    private var generated = 0
    private var rounds = 0
    private var proposedDraftTokens = 0
    private var acceptedDraftTokens = 0
    private var handler: TextToolTokenLoopHandler
    private var draftTail: Int?
    private(set) var anchor: Int
    private(set) var finished = false
    var proposals: [Int] = []

    var cancelled: Bool { lock.withLock { cancellationRequested } }
    var needsPrefill: Bool { cursor < prompt.count - 1 }
    var canPropose: Bool {
      !cancelled && proposals.count < limit - generated - 1
        && !(proposals.last.map(isStop) ?? false)
    }

    init(
      context: ModelContext,
      prompt: [Int],
      prefix: Int,
      limit: Int,
      parameters: GenerateParameters,
      target: [KVCache],
      draft: [KVCache],
      output: AsyncStream<Generation>.Continuation,
      permit: BatchPermit?
    ) {
      self.permit = permit
      self.prompt = prompt
      cursor = prefix
      self.limit = limit
      self.target = target
      self.draft = draft
      self.output = output
      anchor = prompt[prompt.count - 1]
      sampler = parameters.sampler()
      var greedy = parameters
      greedy.temperature = 0
      draftSampler = greedy.sampler()
      progress = parameters.prefill.progress
      didVerify = parameters.textProgress?.didVerifyMTPRound
      handler = TextToolTokenLoopHandler(
        tokenizer: context.tokenizer,
        stopStrings: context.configuration.effectiveStopStrings,
        format: context.configuration.toolCallFormat ?? .json,
        textProgress: parameters.textProgress)
      var ids = Set(
        stopTokenIDs(
          eosTokenIDs: context.configuration.eosTokenIds,
          tokenizerEOS: context.tokenizer.eosTokenId,
          extraEOSTokens: context.configuration.extraEOSTokens,
          tokenID: context.tokenizer.convertTokenToId))
      if let unknown = context.tokenizer.unknownTokenId { ids.insert(unknown) }
      stops = ids
    }

    func cancel() { lock.withLock { cancellationRequested = true } }

    func abortGeneration() {
      cancel()
      output.finish()
    }

    func nextPrefix(chunk: Int) -> [Int] {
      let end = min(cursor + chunk, prompt.count - 1)
      defer { cursor = end }
      return Array(prompt[cursor..<end])
    }

    func reportPrefix() {
      if !cancelled { progress?(cursor, prompt.count) }
    }

    func draftInput() -> [Int] {
      if let previous = proposals.last { return [previous] }
      if let tail = draftTail {
        draftTail = nil
        return [tail, anchor]
      }
      return [anchor]
    }

    private func isStop(_ token: Int) -> Bool {
      stops.contains(token) || handler.additionalStopTokenIDs.contains(token)
    }

    private func reportVerification() {
      // The sampler verifies one position at a time. Record its decision before
      // the text decoder can publish a fragment or flush buffered text at EOS.
      didVerify?(
        .init(
          roundCount: rounds,
          draftTokenCount: proposedDraftTokens,
          acceptedDraftTokenCount: acceptedDraftTokens,
          targetModelCallCount: rounds,
          draftModelCallCount: proposedDraftTokens,
          targetVerifiedTokenCount: proposedDraftTokens + rounds,
          emittedTokenCount: generated))
    }

    func verify(logits: MLXArray) -> Int {
      if ready == nil {
        ready = Date()
        progress?(prompt.count, prompt.count)
      }
      // The verifier evaluated every proposal in this row, including rejected suffixes.
      rounds += 1
      proposedDraftTokens += proposals.count
      let previouslyAccepted = acceptedDraftTokens
      for position in 0...proposals.count {
        if cancelled { break }
        let token = sampler.sample(logits: logits[0..., position, 0...]).item(Int.self)
        let stop = isStop(token)
        let matched = !stop && position < proposals.count && proposals[position] == token
        if matched { acceptedDraftTokens += 1 }
        reportVerification()
        if stop {
          if handler.receivesStopTokens {
            _ = handler.onStopToken(token, logProbabilities: nil, emit: emit)
          }
          finish(.stop)
          break
        }
        generated += 1
        anchor = token
        switch handler.onToken(token, logProbabilities: nil, emit: emit) {
        case .cancelled: cancel()
        case .stop: finish(.stop)
        case .more:
          if generated == limit { finish(.length) }
        }
        // Draw only through the first mismatch. Sampling later logits
        // would consume random numbers for context the target rejected.
        if !matched || finished || cancelled { break }
      }
      let accepted = acceptedDraftTokens - previouslyAccepted
      trimRejected(accepted)
      return accepted
    }

    private func trimRejected(_ accepted: Int) {
      let rejected = proposals.count - accepted
      if rejected > 0 {
        // The target consumed every proposal. The draft consumed all but
        // its final proposal when it computed that proposal's logits.
        for layer in target { layer.trim(rejected) }
        if rejected > 1 {
          for layer in draft { layer.trim(rejected - 1) }
        }
      } else {
        // On full acceptance the draft needs its last proposal before
        // the new anchor. Process both together on the next draft call.
        draftTail = proposals.last
      }
      proposals.removeAll(keepingCapacity: true)
    }

    private func emit(_ event: sending Generation) -> Bool {
      if case .terminated = output.yield(event) { return false }
      return true
    }

    private func finish(_ reason: GenerateStopReason) {
      finished = true
      _ = handler.onGenerationEnd(emit: emit)
      let boundary = ready ?? start
      output.yield(
        handler.infoEvent(
          .init(
            promptTokenCount: prompt.count,
            generationTokenCount: generated,
            promptTime: boundary.timeIntervalSince(start),
            generationTime: Date().timeIntervalSince(boundary),
            stopReason: reason,
            proposedDraftTokens: proposedDraftTokens,
            acceptedDraftTokens: acceptedDraftTokens)))
      output.finish()
    }
  }
}
