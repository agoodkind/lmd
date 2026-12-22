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
}

// MARK: - ModelContainer

extension ModelContainer {
  func prepareChat(
    input: UserInput, deepseekPrompt: String?, visionMessages: [Chat.Message]?
  ) async throws -> LMInput {
    guard let deepseekPrompt else { return try await prepare(input: input) }
    if let visionMessages {
      var rendered = UserInput(prompt: deepseekPrompt, images: visionMessages.flatMap(\.images))
      rendered.prompt = .text(deepseekPrompt)
      return try await prepare(input: rendered)
    }
    let tokenizer = await self.tokenizer
    let ids = tokenizer.encode(text: deepseekPrompt, addSpecialTokens: false)
    return LMInput(tokens: MLXArray(ids.map(Int32.init)))
  }
}
