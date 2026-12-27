//
//  ModelTurn.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-26.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXLMCommon
import MLXVLM
import os

private let log = AppLogger.logger(category: "ModelTurn")

/// Locks the model container while one reply evaluates one token.
///
/// The library runs each reply on its own thread outside the container. Qwen4 compiles its
/// layers once per thread. During that trace, MLX replaces the shared weights with
/// placeholders. Another thread that reads those weights ends the process.
final class ModelTurn: Sendable {
  private let container: ModelContainer
  private let current = OSAllocatedUnfairLock<AsyncStream<Void>.Continuation?>(initialState: nil)

  init?(_ container: ModelContainer, model: any LanguageModel) {
    guard model is Qwen4MoE else { return nil }
    self.container = container
  }

  /// Ends the current turn, waits for any suspension and takes the next turn in arrival order.
  func beforeNextToken(
    _ suspension: (@Sendable () async -> Void)? = nil
  ) -> @Sendable () async -> Void {
    { [self] in
      release()
      await suspension?()
      await acquire()
    }
  }

  func release(after producer: Task<Void, Never>) {
    Task {
      await producer.value
      release()
    }
  }

  func release() {
    let turn = current.withLock { state in
      defer { state = nil }
      return state
    }
    turn?.finish()
  }

  private func acquire() async {
    let (turn, end) = AsyncStream<Void>.makeStream()
    await withCheckedContinuation { entered in
      Task { [container] in
        await container.perform { _ in
          entered.resume()
          for await _ in turn { continue }
        }
      }
    }
    current.withLock { $0 = end }
    log.debug("turn.acquired")
  }
}
