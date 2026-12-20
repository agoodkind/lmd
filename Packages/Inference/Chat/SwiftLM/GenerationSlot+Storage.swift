//
//  GenerationSlot+Storage.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXLMCommon
import os

private let log = AppLogger.logger(category: "GenerationSlotStorage")

extension GenerationSlot {
  struct Storage: Sendable {
    var finalize: (@Sendable () async -> Void)?
    var session: (disk: ActiveAttentionDisk, store: ActiveAttentionStore)?
  }

  var cachedPromptTokens: Int { prefill.reuse.cachedTokens }
  var checksGenerationStorage: Bool { checkReads != nil || activeAttention != nil }

  var activeAttention: (disk: ActiveAttentionDisk, store: ActiveAttentionStore)? {
    get { storage.withLock { $0.session } }
    set { storage.withLock { $0.session = newValue } }
  }

  func setReplyFinalizer(_ finalize: @escaping @Sendable () async -> Void) {
    storage.withLock { $0.finalize = finalize }
  }

  func checkGenerationStorage() throws {
    try checkReads?()
    guard let store = activeAttention?.store else { return }
    do {
      try store.check()
    } catch is CancellationError {
      // A client can stop the producer during a read of the next token's history.
      if storage.withLock({ $0.finalize != nil }) { throw CancellationError() }
      try Task.checkCancellation()
    }
  }

  func rejectFailedRead(_ output: AsyncStream<String>.Continuation) async -> Bool {
    do {
      try checkGenerationStorage()
      return false
    } catch {
      log.error("generation.read_failed error=\(String(describing: error), privacy: .private)")
      if activeAttention != nil {
        await finishReply()
        if error is CancellationError {
          await finishStats()
          output.finish()
          return true
        }
      }
      output.yield(sseErrorChunk(error))
      output.yield("data: [DONE]\r\n\r\n")
      await finishStats()
      output.finish()
      return true
    }
  }

  func finishReply() async {
    let finalize = storage.withLock { state in
      defer { state.finalize = nil }
      return state.finalize
    }
    await finalize?()
    activeAttention?.store.close()
  }
}
