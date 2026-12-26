//
//  CachedGeneration.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import DFlash
import LMDServing
import MLX
import MLXInferenceCore
import MLXLMCommon

private let log = AppLogger.logger(category: "CachedGeneration")

typealias PreparedGeneration = (AsyncStream<Generation>, (() async -> Void)?)

// MARK: - CachedGeneration

struct CachedGeneration {
  let container: ModelContainer
  let config: ServerConfig
  let params: GenerateParameters
  let lmInput: LMInput
  let promptTokens: [Int]
  let promptCache: PromptCache
  let cacheScope: PromptCacheScope
  let slot: GenerationSlot
  let coreMLPrefill: CoreMLPrefill?
  let draftModelRef: DraftModelRef?
  let numDraftTokens: Int
  var genComponents = GenerationComponents()
  var toolSpecs: [[String: any Sendable]]?
  var enableThinking = false
  var thinkingPreOpened = false
  var protected = 0

  // One caller consumes the stream or resumes preparation after releasing the model.
  private enum Start: @unchecked Sendable {
    case ready(PreparedGeneration)
    case pending(() async throws -> PreparedGeneration)
  }

  func start() async throws -> PreparedGeneration {
    let start = try await container.perform(nonSendable: self) { context, request in
      try request.slot.checkGenerationStorage()
      return try await request.prepare(context.withInlineReasoning)
    }
    switch start {
    case .ready(let result): return result
    case .pending(let run): return try await run()
    }
  }

  func decoder(tokenizer: any MLXLMCommon.Tokenizer, configuration: ModelConfiguration)
    -> ChatTokenLoopHandler
  {
    makeChatTokenLoopHandler(
      tokenizer: tokenizer,
      configuration: configuration,
      tools: toolSpecs,
      toolCallPolicy: params.toolCallPolicy,
      enableThinking: enableThinking,
      thinkingPreOpened: thinkingPreOpened
    )
  }

  private func prepare(_ context: ModelContext) async throws -> Start {
    let handler = ObservedTokens(
      decoder(tokenizer: context.tokenizer, configuration: context.configuration),
      progress: params.textProgress)
    if let disk = config.activeDisk {
      // Each active disk store owns one request and cannot reuse another prompt.
      let stream = try slot.activeGeneration(
        .init(
          disk: disk,
          input: lmInput,
          parameters: params,
          context: context,
          draft: draftModelRef,
          proposals: numDraftTokens,
          components: genComponents,
          handler: handler
        )
      )
      return .ready((stream, nil))
    }

    let prompt = try await RestoredPrompt(request: self, context: context)
    if let permit = prompt.suspensionSlot?.permit,
      promptTokens.count > prompt.parameters.prefill.resolvedStepSize()
    {
      let modelID = ObjectIdentifier(context.model)
      return .pending {
        try await prompt.resume(modelID: modelID, permit: permit, handler: handler)
      }
    }

    let input = try await prompt.preparePrefix { segment in
      _ = try TokenIterator(
        input: segment,
        model: context.model,
        cache: prompt.cache,
        state: prompt.state,
        parameters: prompt.parameters
      )
    }
    return .ready(try await prompt.begin(context, input: input, handler: handler, iterator: nil))
  }
}

// MARK: - RestoredPrompt

extension RestoredPrompt {
  // Long prompts release the model between chunks. Check its identity again before decoding.
  func resume(
    modelID: ObjectIdentifier,
    permit: BatchPermit,
    handler: ChatHandler
  ) async throws -> PreparedGeneration {
    let gate = permit.beforeNextToken()
    let input = try await preparePrefix { segment in
      _ = try await TokenIterator(
        input: segment,
        container: request.container,
        modelID: modelID,
        cache: cache,
        state: state,
        parameters: parameters,
        beforeNextChunk: gate
      )
      try Task.checkCancellation()
    }
    let iterator = try await TokenIterator(
      input: input,
      container: request.container,
      modelID: modelID,
      cache: cache,
      state: state,
      parameters: parameters,
      components: request.genComponents,
      beforeNextChunk: gate
    )
    let decode = { (current: ModelContext) async throws -> PreparedGeneration in
      try Task.checkCancellation()
      guard ObjectIdentifier(current.model) == modelID else {
        throw ValidationError("The model changed during prompt preparation. Restart the request.")
      }
      return try await self.begin(
        current.withInlineReasoning,
        input: input,
        handler: handler,
        iterator: iterator
      )
    }
    return try await request.container.perform(nonSendable: decode) { current, run in
      try await run(current)
    }
  }
}
