//
//  SpecPrefill.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import DFlash
import Foundation
import LMDModels
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "SpecPrefill")

struct SpecPrefill: Sendable {
  struct Metadata: Decodable {
    private static let defaultSlidingWindowStart = 28

    let vocabSize: Int
    let maxPositionEmbeddings: Int
    let usesSlidingWindow: Bool

    private enum Key: String, CodingKey {
      case modelType = "model_type"
      case textConfig = "text_config"
      case vocabSize = "vocab_size"
      case maxPositionEmbeddings = "max_position_embeddings"
      case numHiddenLayers = "num_hidden_layers"
      case numAttentionHeads = "num_attention_heads"
      case useSlidingWindow = "use_sliding_window"
      case slidingWindow = "sliding_window"
      case layerTypes = "layer_types"
      case maxWindowLayers = "max_window_layers"
    }

    init(from decoder: Decoder) throws {
      let root = try decoder.container(keyedBy: Key.self)
      let type = try root.decode(String.self, forKey: .modelType)
      let fields: KeyedDecodingContainer<Key>
      switch type {
      case "qwen2", "qwen3", "llama":
        fields = root
      case "qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_8", "qwen3_8_moe", "qwen3_8_text":
        let text: Decoder
        if root.contains(.textConfig) {
          guard !type.hasSuffix("_text") else {
            throw ValidationError("Use flat text dimensions for \(type).")
          }
          text = try root.superDecoder(forKey: .textConfig)
        } else {
          text = decoder
        }
        fields = try text.container(keyedBy: Key.self)
        let family = type.hasPrefix("qwen3_5") ? "qwen3_5" : "qwen3_8"
        if let inner = try fields.decodeIfPresent(String.self, forKey: .modelType),
          ![family, "\(family)_text", "\(family)_moe", "\(family)_moe_text"].contains(inner)
        {
          throw ValidationError("Match text_config.model_type to \(type).")
        }
        guard try fields.decode(Int.self, forKey: .numAttentionHeads) > 0 else {
          throw ValidationError("Use a positive num_attention_heads value for SpecPrefill.")
        }
        guard try fields.decode(Int.self, forKey: .numHiddenLayers) > 0,
          try Qwen35TextConfiguration(from: text).resolvedLayerTypes.contains("full_attention")
        else {
          throw ValidationError(
            "SpecPrefill needs at least one full-attention layer in each checkpoint.")
        }
      default:
        throw ValidationError("Choose a Qwen2, Qwen3, Qwen3.5, Qwen3.8 or Llama text checkpoint.")
      }
      usesSlidingWindow = try type == "qwen3" && Self.qwen3UsesSlidingWindow(root)
      vocabSize = try fields.decode(Int.self, forKey: .vocabSize)
      maxPositionEmbeddings = try fields.decode(Int.self, forKey: .maxPositionEmbeddings)
      guard vocabSize > 0, maxPositionEmbeddings > 0, maxPositionEmbeddings <= Int32.max else {
        throw ValidationError("Check the SpecPrefill vocabulary and context length.")
      }
    }

    private static func qwen3UsesSlidingWindow(_ fields: KeyedDecodingContainer<Key>) throws -> Bool
    {
      guard try fields.decodeIfPresent(Bool.self, forKey: .useSlidingWindow) == true else {
        return false
      }
      let layers = try fields.decode(Int.self, forKey: .numHiddenLayers)
      let window = try fields.decodeIfPresent(Int.self, forKey: .slidingWindow)
      let full: Int
      if let types = try fields.decodeIfPresent([String].self, forKey: .layerTypes) {
        guard types.count == layers,
          types.allSatisfy({ $0 == "full_attention" || $0 == "sliding_attention" })
        else {
          throw ValidationError(
            "Provide one full_attention or sliding_attention entry per Qwen3 layer.")
        }
        full = types.count { $0 == "full_attention" }
      } else if window != nil {
        // Qwen3 counts full-attention layers from the bottom when layer_types is absent.
        full =
          try fields.decodeIfPresent(Int.self, forKey: .maxWindowLayers)
          ?? defaultSlidingWindowStart
      } else {
        return false
      }
      guard full > 0 else {
        throw ValidationError(
          "SpecPrefill needs at least one full-attention layer in each checkpoint.")
      }
      guard full < layers else { return false }
      guard let window, window > 0 else {
        throw ValidationError("Set a positive sliding_window for Qwen3 sliding attention.")
      }
      return true
    }

    static func load(_ url: URL) throws -> Self {
      try JSONDecoder().decode(
        Self.self,
        from: Data(contentsOf: url.appendingPathComponent("config.json")))
    }
  }

  let draft: ModelContainer
  let capacity: Int
  let targetLimit: Int
  private let preparation: AsyncSemaphore
  private let onQueue: @Sendable () -> Void
  private let beforeScoring: @Sendable () async -> Void

  init(
    draft: ModelContainer,
    capacity: Int,
    targetLimit: Int,
    onQueue: @escaping @Sendable () -> Void = { () },
    beforeScoring: @escaping @Sendable () async -> Void = { () }
  ) {
    self.draft = draft
    self.capacity = capacity
    self.targetLimit = targetLimit
    self.preparation = AsyncSemaphore(limit: 1, preemption: true)
    self.onQueue = onQueue
    self.beforeScoring = beforeScoring
  }

  // ModelContainer serializes access through a queue that cannot cancel pending reads.
  // Wait here before requesting the tokenizer, processor or target model.
  func reservePreparation() async throws -> GenerationSlot {
    guard let admission = preparation.admission else {
      throw ValidationError("SpecPrefill requires an admission queue.")
    }
    let permit = admission.permit(priority: .normal)
    guard await admission.wait(permit, onQueue: onQueue) else { throw CancellationError() }
    return GenerationSlot(semaphore: preparation, permit: permit)
  }

  struct Checkpoints {
    private let scorer: URL
    let capacity: Int
    let targetLimit: Int

    init(target: URL, scorer: URL, limit: Int?) throws {
      let main = try Metadata.load(target)
      guard !main.usesSlidingWindow else {
        throw ValidationError("Choose a Qwen3 target without sliding attention for SpecPrefill.")
      }
      let other = try Metadata.load(scorer)
      let length = limit ?? main.maxPositionEmbeddings
      guard length > 0 else {
        throw ValidationError("Specify a positive SpecPrefill context length.")
      }
      let maximum = min(
        length - 1, other.maxPositionEmbeddings - SpecPrefillScorer.defaultLookahead)
      guard target.resolvingSymlinksInPath() != scorer.resolvingSymlinksInPath(),
        main.vocabSize == other.vocabSize, length <= main.maxPositionEmbeddings,
        try SpecPrefillPlan(promptCount: maximum) != nil
      else {
        throw ValidationError(
          "Select separate checkpoints with matching vocabularies and room for sparse prefill.")
      }
      let files = [target, scorer].map { $0.appendingPathComponent("tokenizer.json") }
      let targetTokens = try Data(contentsOf: files[0], options: .mappedIfSafe)
      guard try targetTokens == Data(contentsOf: files[1], options: .mappedIfSafe) else {
        throw ValidationError("Select a scoring model with the same tokenizer as the target.")
      }
      self.scorer = scorer
      self.capacity = other.maxPositionEmbeddings
      self.targetLimit = length
    }

    func load() async throws -> SpecPrefill {
      let loaded = try await LLMModelFactory.shared.loadContainer(
        from: scorer,
        using: TransformersTokenizerLoader(modelId: scorer.path))
      return SpecPrefill(draft: loaded, capacity: capacity, targetLimit: targetLimit)
    }
  }

  // Render the leading system, developer and tool definitions with a different first user
  // message. The common prefix includes the template's own instructions and role markers.
  static func protectedTokens(
    messages: [ChatCompletionRequest.Message],
    tools: [[String: any Sendable]]?,
    context: [String: any Sendable],
    tokens: [Int],
    container: ModelContainer
  ) async throws -> Int {
    guard try SpecPrefillPlan(promptCount: tokens.count) != nil else { return 0 }
    let leading = messages.prefix { $0.role == "system" || $0.role == "developer" }
    guard leading.count < messages.count else { return tokens.count }
    let remaining = messages.dropFirst(leading.count)
    guard !remaining.contains(where: { $0.role == "system" || $0.role == "developer" }) else {
      return tokens.count
    }
    let probe = UserInput(
      chat: leading.map { $0.toChatMessage() } + [.user("SpecPrefill prefix probe")],
      tools: tools,
      additionalContext: context)
    let template = try await container.prepare(input: probe).text.tokens.asArray(Int.self)
    return zip(template, tokens).prefix { $0 == $1 }.count
  }

  func select(
    tokens: [Int], protected: Int, restored: Int, seed: UInt64?, step: Int
  ) async throws -> (runs: [Range<Int>], skipped: Int)? {
    guard
      let plan = try SpecPrefillPlan(
        promptCount: tokens.count, cachedCount: restored, protectedPrefixCount: protected)
    else { return nil }
    // A short scoring model cannot rank this suffix. Keep the target's complete prefill.
    guard plan.scoreRange.count <= capacity - SpecPrefillScorer.defaultLookahead else { return nil }
    await beforeScoring()
    try Task.checkCancellation()
    let scores = try await draft.perform { [capacity] context in
      try plan.draftScores(
        model: context.model,
        tokens: tokens,
        contextLength: capacity,
        prefillStepSize: step,
        seed: seed)
    }
    let runs = try plan.runs(importance: scores)
    let skipped = plan.kickoffIndex - restored - runs.reduce(0) { $0 + $1.count }
    guard skipped > 0 else { return nil }
    return (runs, skipped)
  }
}
