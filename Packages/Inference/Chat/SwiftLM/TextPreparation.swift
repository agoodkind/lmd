//
//  TextPreparation.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import os

private let log = AppLogger.logger(category: "TextPreparation")

// Only the requesting task reads the result after ModelContainer releases the model.
struct GenerationStep<Value>: @unchecked Sendable {
  let value: Value

  init(_ value: Value) {
    self.value = value
  }
}

// MARK: - TokenIterator

extension TokenIterator {
  /// Wait for each permit outside the model container. Custom models use a single permit.
  init(
    input: LMInput,
    container: ModelContainer,
    modelID: ObjectIdentifier,
    cache: [KVCache]?,
    state: LMOutput.State?,
    parameters: GenerateParameters,
    components: GenerationComponents = .init(),
    beforeNextChunk: @Sendable () async -> Void
  ) async throws {
    var pending = TextPreparation.start(input, cache, state)
    while true {
      try Task.checkCancellation()
      await beforeNextChunk()
      try Task.checkCancellation()
      let result = try await container.perform(nonSendable: pending) { context, request in
        try Task.checkCancellation()
        guard ObjectIdentifier(context.model) == modelID else {
          throw ModelFactoryError.invalidConfiguration(
            "The model changed during prompt preparation. Restart the request.")
        }
        return try GenerationStep(
          request.advance(
            model: context.model, parameters: parameters, components: components))
      }
      pending = result.value
      try Task.checkCancellation()
      if case .ready(let iterator) = pending {
        log.debug("prefill.completed")
        self = iterator
        return
      }
    }
  }
}

// MARK: - TextPreparation

private enum TextPreparation {
  case processing(LMInput, TokenIterator, PrefillParameters.Chunks, LMOutput.State?)
  case ready(TokenIterator)
  case start(LMInput, [KVCache]?, LMOutput.State?)

  func advance(
    model: any LanguageModel, parameters: GenerateParameters, components: GenerationComponents
  ) throws -> Self {
    let input: LMInput
    var iterator: TokenIterator
    var chunks: PrefillParameters.Chunks
    var state: LMOutput.State?
    switch self {
    case let .start(original, cache, initial):
      var options = parameters
      if model is any LLMModel, !model.capabilities.contains(.blockDiffusion),
        original.image == nil, original.video == nil, original.audio == nil,
        original.multimodalTokenTypes == nil, original.text.mask == nil,
        original.text.tokens.ndim == 1, parameters.activeAttention == nil,
        cache?.contains(where: { $0 is any SparsePromptCache }) != true
      {
        options.prefill.deferredTextChunks = OSAllocatedUnfairLock(initialState: nil)
      }
      iterator = try TokenIterator(
        input: original,
        model: model,
        cache: cache,
        state: initial,
        parameters: options,
        components: components)
      guard let schedule = options.prefill.deferredTextChunks?.withLock({ $0 }) else {
        return .ready(iterator)
      }
      chunks = schedule
      input = original
      state = initial
    case let .processing(original, current, schedule, previous):
      input = original
      iterator = current
      chunks = schedule
      state = previous
    case .ready:
      return self
    }
    let start = Date.timeIntervalSinceReferenceDate
    if chunks.hasNext {
      try chunks.advanceText(input.text, model: model, cache: iterator.cache, state: &state)
      iterator.promptPrefillTime += Date.timeIntervalSinceReferenceDate - start
      return .processing(input, iterator, chunks, state)
    }
    try iterator.finishPreparation(
      input: input, result: .tokens(input.text[chunks.processed...]), prefill: parameters.prefill)
    iterator.promptPrefillTime += Date.timeIntervalSinceReferenceDate - start
    return .ready(iterator)
  }
}
