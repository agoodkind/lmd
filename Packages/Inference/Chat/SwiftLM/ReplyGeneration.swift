//
//  ReplyGeneration.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import MLX
import MLXLMCommon
import os

private let log = AppLogger.logger(category: "ReplyGeneration")

extension BatchPermit {
  func beforeNextToken() -> @Sendable () async -> Void {
    let signal = BatchSignal()
    return {
      while !Task.isCancelled {
        let suspended = await Self.suspendedIDs([self], signal: signal)
        guard !Task.isCancelled, self.isSuspended(in: suspended) else { return }
        await signal.wait()
      }
    }
  }
}

// MARK: - ReplyGeneration

struct ReplyGeneration: Sendable {
  let stream: AsyncStream<Generation>
  private let producer: Task<Void, Never>
  private let recorded: OSAllocatedUnfairLock<[Int]>

  init(
    input: LMInput,
    cache: [KVCache],
    parameters: GenerateParameters,
    context: ModelContext,
    components: GenerationComponents,
    handler: ChatHandler? = nil,
    recurrent: RecurrentReply? = nil,
    state: LMOutput.State? = nil,
    permit: BatchPermit? = nil,
    preparedIterator: TokenIterator? = nil,
    turn: ModelTurn? = nil
  ) throws {
    let iterator =
      try preparedIterator
      ?? TokenIterator(
        input: input,
        model: context.model,
        cache: cache,
        state: state,
        parameters: parameters,
        components: components)
    let base =
      handler
      ?? ChatHandler(
        makeChatTokenLoopHandler(
          tokenizer: context.tokenizer,
          configuration: context.configuration,
          tools: nil,
          toolCallPolicy: parameters.toolCallPolicy),
        progress: parameters.textProgress)
    let result = OSAllocatedUnfairLock(initialState: [Int]())
    let gate = permit?.beforeNextToken()
    let run = generateLoopTask(
      promptTokenCount: input.text.tokens.size,
      modelConfiguration: context.configuration,
      tokenizer: context.tokenizer,
      iterator: iterator,
      beforeNextToken: turn?.beforeNextToken(gate) ?? gate,
      handler: Recorder(base: base, result: result, recurrent: recurrent))
    turn?.release(after: run.1)
    stream = run.0
    producer = run.1
    recorded = result
  }

  /// Wait for the producer's MLX synchronization before inspecting its cache.
  func finish() async -> [Int] {
    producer.cancel()
    await producer.value
    return recorded.withLock { $0 }
  }

  private struct Recorder: TokenLoopHandler {
    typealias Output = Generation

    var base: ChatHandler
    let result: OSAllocatedUnfairLock<[Int]>
    let recurrent: RecurrentReply?
    var tokens: [Int] = []

    var additionalStopTokenIDs: Set<Int> { base.additionalStopTokenIDs }
    var receivesStopTokens: Bool { base.receivesStopTokens }

    mutating func onToken(
      _ token: Int,
      logProbabilities: DeferredTokenLogProbabilities?,
      emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
      // The decoder can buffer a token or emit several events for it.
      tokens.append(token)
      recurrent?.observe(generated: tokens.count)
      return base.onToken(token, logProbabilities: logProbabilities, emit: emit)
    }

    mutating func onStopToken(
      _ token: Int,
      logProbabilities: DeferredTokenLogProbabilities?,
      emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
      base.onStopToken(token, logProbabilities: logProbabilities, emit: emit)
    }

    mutating func onGenerationEnd(
      emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
      let disposition = base.onGenerationEnd(emit: emit)
      result.withLock { [tokens] output in output = tokens }
      return disposition
    }

    func infoEvent(_ info: GenerateCompletionInfo) -> Generation {
      base.infoEvent(info)
    }
  }
}
