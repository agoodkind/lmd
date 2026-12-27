//
//  BatchTokenHandler.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-26.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXLMCommon

private let log = AppLogger.logger(category: "BatchTokenHandler")

/// Decodes a batch row as plain text or with the chat decoder that parses tools and reasoning.
struct BatchTokenHandler: TokenLoopHandler {
  typealias Output = Generation

  private var text: ObservedTokens<TextToolTokenLoopHandler>?
  private var chat: ChatHandler?

  init(_ context: ModelContext, chat: ChatHandler?, progress: TextTokenProgress?) {
    self.chat = chat
    text = chat == nil ? context.textHandler(progress: progress) : nil
  }

  var additionalStopTokenIDs: Set<Int> {
    chat?.additionalStopTokenIDs ?? text?.additionalStopTokenIDs ?? []
  }

  var receivesStopTokens: Bool { chat?.receivesStopTokens ?? text?.receivesStopTokens ?? false }

  mutating func onToken(
    _ token: Int,
    logProbabilities: DeferredTokenLogProbabilities?,
    emit: (sending Generation) -> Bool
  ) -> TokenLoopDisposition {
    chat?.onToken(token, logProbabilities: logProbabilities, emit: emit)
      ?? text?.onToken(token, logProbabilities: logProbabilities, emit: emit) ?? .cancelled
  }

  mutating func onStopToken(
    _ token: Int,
    logProbabilities: DeferredTokenLogProbabilities?,
    emit: (sending Generation) -> Bool
  ) -> TokenLoopDisposition {
    chat?.onStopToken(token, logProbabilities: logProbabilities, emit: emit)
      ?? text?.onStopToken(token, logProbabilities: logProbabilities, emit: emit) ?? .cancelled
  }

  mutating func onGenerationEnd(emit: (sending Generation) -> Bool) -> TokenLoopDisposition {
    chat?.onGenerationEnd(emit: emit) ?? text?.onGenerationEnd(emit: emit) ?? .cancelled
  }

  func infoEvent(_ info: GenerateCompletionInfo) -> Generation {
    chat?.infoEvent(info) ?? text?.infoEvent(info) ?? .info(info)
  }
}
