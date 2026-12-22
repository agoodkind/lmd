//
//  ChatCompletionRequest+Preparation.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "ChatCompletionRequestPreparation")

extension ChatCompletionRequest {
  func generationMessages(in config: ServerConfig, dflash: Bool) throws -> [Chat.Message] {
    if config.deepseekOCR {
      return [try ocrMessage(unlimitedBase: config.unlimitedOCR)]
    }
    if config.glm4v { return try glm4vMessages() }
    if config.qwen3Omni { return try qwen3OmniMessages(stillImages: config.isVision) }
    if config.isVision, let family = config.indexedTextFamily {
      return try visionDraftMessages(decoder: family)
    }
    if config.isVision, config.mtp || dflash {
      return try visionDraftMessages(decoder: config.mtp ? "MTP" : "DFlash")
    }
    return messages.map { $0.toChatMessage() }
  }

  func prompt(
    in config: ServerConfig,
    turns: [Chat.Message],
    tools: [[String: any Sendable]]?,
    context: [String: any Sendable]
  ) throws -> Prompt {
    if config.deepseekV41 {
      let text = try DeepSeekV41Chat.render(
        messages,
        tools: tools,
        context: context,
        includeImageMarkers: config.isVision
      )
      guard config.isVision else { return .deepSeekText(text) }
      var input = UserInput(prompt: text, images: turns.flatMap(\.images))
      input.prompt = .text(text)
      return .input(input)
    }
    if config.flint {
      return .input(
        UserInput(messages: flintMessages(turns), tools: tools, additionalContext: context)
      )
    }
    return .input(UserInput(chat: turns, tools: tools, additionalContext: context))
  }

  enum Prompt {
    case input(UserInput)
    case deepSeekText(String)

    func prepare(in container: ModelContainer) async throws -> LMInput {
      switch self {
      case .input(let input): return try await container.prepare(input: input)
      case .deepSeekText(let prompt):
        let tokenizer = await container.tokenizer
        let ids = tokenizer.encode(text: prompt, addSpecialTokens: false)
        return LMInput(tokens: MLXArray(ids.map(Int32.init)))
      }
    }
  }
}
