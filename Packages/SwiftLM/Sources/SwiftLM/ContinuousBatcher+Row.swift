//
//  ContinuousBatcher+Row.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "ContinuousBatcherRow")

extension ContinuousBatcher {
  // Only the model container's serial executor reads or mutates each row's MLX arrays and decoder.
  // The actor adds and removes rows by identity between model calls.
  final class Row: @unchecked Sendable {
    let id = UUID()
    let permit: BatchPermit?
    let prompt: [Int]
    var scope: PromptCacheScope?
    var visionDelta: Int?
    let limit: Int
    var cache: [KVCache]
    var snapshotLayers: [KVCache] { indexed?.layers ?? cache }
    var indexed: Qwen4PromptState?
    let storage: Qwen4ExpertStreaming?
    let sampler: any LogitSampler
    let progress: (@Sendable (Int, Int) -> Void)?
    let prefill: PrefillState
    var capturesReply: Bool
    let stopIDs: Set<Int>
    let output: AsyncStream<Generation>.Continuation
    let start = Date()
    private let lock = NSLock()
    private var cancelled = false
    private var finished = false
    var isCancelled: Bool { lock.withLock { cancelled } }

    @discardableResult
    func cancel() -> Bool {
      lock.withLock {
        guard !finished else { return false }
        cancelled = true
        return true
      }
    }

    var handler: TextToolTokenLoopHandler
    var visionState: LMOutput.State?
    var recurrent: RecurrentBatchPrompt?
    var prefillEnd: Date?
    var promptIndex = 0
    var generated = 0
    private(set) var generatedIDs: [Int] = []
    private var completion: GenerateCompletionInfo?
    var previousToken = 0

    init(
      context: ModelContext,
      prompt: [Int],
      limit: Int,
      parameters: GenerateParameters,
      cache: [KVCache],
      scope: PromptCacheScope?,
      prefill: PrefillState,
      output: AsyncStream<Generation>.Continuation,
      permit: BatchPermit?
    ) {
      self.permit = permit
      self.prompt = prompt
      self.scope = scope
      self.limit = limit
      self.sampler = parameters.sampler()
      self.progress = parameters.prefill.progress
      self.prefill = prefill
      self.capturesReply = PromptCache.supportsReply(cache, allowStored: true)
      self.cache = cache
      self.storage =
        (context.model as? Qwen4MoEModel)?.expertStreaming
        ?? (context.model as? MLXLLM.Qwen35Model)?.expertStreaming
      self.output = output
      self.handler = TextToolTokenLoopHandler(
        tokenizer: context.tokenizer,
        stopStrings: context.configuration.effectiveStopStrings,
        format: context.configuration.toolCallFormat ?? .json,
        textProgress: parameters.textProgress)
      var stop = Set(
        stopTokenIDs(
          eosTokenIDs: context.configuration.eosTokenIds,
          tokenizerEOS: context.tokenizer.eosTokenId,
          extraEOSTokens: context.configuration.extraEOSTokens,
          tokenID: context.tokenizer.convertTokenToId))
      if let unknown = context.tokenizer.unknownTokenId { stop.insert(unknown) }
      self.stopIDs = stop
    }

    func nextInput(stepSize: Int) -> [Int] {
      guard promptIndex < prompt.count else { return [previousToken] }
      let end = min(promptIndex + stepSize, prompt.count)
      let stop = recurrent?.nextStop(after: promptIndex, through: end) ?? end
      defer { promptIndex = stop }
      return Array(prompt[promptIndex..<stop])
    }

    func accept(_ token: Int) -> Bool {
      let emit: (sending Generation) -> Bool = { [output] event in
        if case .terminated = output.yield(event) { return false }
        return true
      }
      var reason: GenerateStopReason = .stop
      if stopIDs.contains(token) || handler.additionalStopTokenIDs.contains(token) {
        if handler.receivesStopTokens {
          _ = handler.onStopToken(token, logProbabilities: nil, emit: emit)
        }
      } else {
        generated += 1
        if capturesReply { generatedIDs.append(token) }
        previousToken = token
        switch handler.onToken(token, logProbabilities: nil, emit: emit) {
        case .more where generated < limit: return true
        case .more: reason = .length
        case .cancelled: return false
        case .stop: break
        }
      }
      _ = handler.onGenerationEnd(emit: emit)
      let ready = prefillEnd ?? start
      completion = .init(
        promptTokenCount: prompt.count,
        generationTokenCount: generated,
        promptTime: ready.timeIntervalSince(start),
        generationTime: Date().timeIntervalSince(ready),
        stopReason: reason)
      return false
    }

    func validStorage() -> Bool {
      do {
        try storage?.throwIfFailed()
        return true
      } catch {
        // The HTTP handler reports the stored error when it observes the end of the stream.
        lock.withLock { finished = true }
        output.finish()
        return false
      }
    }

    // Both the batch loop and HTTP finalizer run this under container.perform.
    func finish(model: any LanguageModel, store: PromptCache) async {
      guard !lock.withLock({ finished }), validStorage() else { return }
      if capturesReply,
        let boundary = PromptCache.replyBoundary(
          promptCount: prompt.count, generatedCount: generatedIDs.count)
      {
        // A length stop can leave just the last draw outside the cache.
        if boundary == prompt.count + generatedIDs.count, case .length? = completion?.stopReason,
          cache.allSatisfy({ $0.recurrentPromptState || $0.offset == boundary - 1 }), !isCancelled
        {
          _ = ContinuousBatcher.evaluate(
            model: model, inputs: [[previousToken]], caches: [cache], states: [visionState])
          guard validStorage() else { return }
          eval(cache)
          recurrent?.reply?.observe(generated: generatedIDs.count)
        }
        if let recurrent {
          await recurrent.finish(
            prompt: prompt,
            generated: generatedIDs,
            scope: scope,
            prefill: prefill,
            store: store)
        } else {
          await store.saveReply(
            prompt: prompt,
            generated: generatedIDs,
            cache: cache,
            scope: scope,
            prefill: prefill,
            visionDelta: visionDelta)
        }
      }
      lock.withLock { finished = true }
      if let completion, !isCancelled { output.yield(handler.infoEvent(completion)) }
      output.finish()
    }
  }

}
