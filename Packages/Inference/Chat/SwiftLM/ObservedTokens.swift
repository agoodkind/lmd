//
//  ObservedTokens.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXLMCommon

private let log = AppLogger.logger(category: "ObservedTokens")

typealias ChatHandler = ObservedTokens<ChatTokenLoopHandler>

/// A decoder can combine tokens or emit several text fragments for one token.
struct ObservedTokens<Decoder: TokenLoopHandler>: TokenLoopHandler
where Decoder.Output == Generation {
  typealias Output = Generation

  private var decoder: Decoder
  private var progress: TextTokenProgress?

  init(_ decoder: Decoder, progress: TextTokenProgress?) {
    self.decoder = decoder
    self.progress = progress
  }

  var additionalStopTokenIDs: Set<Int> { decoder.additionalStopTokenIDs }
  var receivesStopTokens: Bool { decoder.receivesStopTokens }
  var canEndForSteering: Bool { decoder.canEndForSteering }

  mutating func onToken(
    _ token: Int,
    logProbabilities: DeferredTokenLogProbabilities?,
    emit: (sending Generation) -> Bool
  ) -> TokenLoopDisposition {
    progress?.record(token)
    if let sample = progress?.didSampleLogProbabilities, let logProbabilities {
      sample(logProbabilities.materialize())
    }
    return decoder.onToken(token, logProbabilities: logProbabilities) { [progress] event in
      Self.publish(event, progress: progress, emit: emit)
    }
  }

  mutating func onStopToken(
    _ token: Int,
    logProbabilities: DeferredTokenLogProbabilities?,
    emit: (sending Generation) -> Bool
  ) -> TokenLoopDisposition {
    decoder.onStopToken(token, logProbabilities: logProbabilities) { [progress] event in
      Self.publish(event, progress: progress, emit: emit)
    }
  }

  mutating func onGenerationEnd(emit: (sending Generation) -> Bool) -> TokenLoopDisposition {
    decoder.onGenerationEnd { [progress] in Self.publish($0, progress: progress, emit: emit) }
  }

  func infoEvent(_ info: GenerateCompletionInfo) -> Generation { decoder.infoEvent(info) }

  private static func publish(
    _ event: sending Generation,
    progress: TextTokenProgress?,
    emit: (sending Generation) -> Bool
  ) -> Bool {
    switch event {
    case .chunk, .reasoning: progress?.willEmitText()
    default: break
    }
    return emit(event)
  }
}

// MARK: - Generation

extension Generation {
  // SwiftLM supplies the last token ID even when the decoder combines several tokens.
  // LMD counts tokens before decoding. A text fragment only needs the decoded string.
  static func chunk(_ text: String, tokenId _: Int) -> Self { .chunk(text) }
}

// MARK: - ObservedTokens

extension ObservedTokens {
  func generate(
    _ iterator: any TokenIteratorProtocol,
    input: LMInput,
    context: ModelContext,
    suspension: GenerationSlot? = nil,
    turn: ModelTurn? = nil
  ) -> AsyncStream<Generation> {
    let gate = suspension?.permit?.beforeNextToken()
    let (stream, producer) = generateLoopTask(
      promptTokenCount: input.text.tokens.size,
      modelConfiguration: context.configuration,
      tokenizer: context.tokenizer,
      iterator: iterator,
      beforeNextToken: turn?.beforeNextToken(gate) ?? gate,
      handler: self)
    turn?.release(after: producer)
    if let suspension, gate != nil {
      suspension.setReplyFinalizer {
        producer.cancel()
        await producer.value
      }
    }
    return stream
  }
}
