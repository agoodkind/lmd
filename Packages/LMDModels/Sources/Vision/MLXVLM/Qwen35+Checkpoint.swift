//
//  Qwen35+Checkpoint.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

extension Qwen35Configuration {
  /// Transformers omits the vocabulary head when it saves the Qwen3.5 base model.
  public var isHeadless: Bool {
    modelType == "qwen3_5" && architectures == ["Qwen3_5Model"]
  }

  var tiedVocabularyHead: Bool { !isHeadless && textConfiguration.tieWordEmbeddings }
}

// MARK: - Qwen35

extension Qwen35 {
  public var usesGGUFWeights: Bool { languageModel.isGGUF }

  public static func gguf(_ config: Qwen35Configuration, moe: Bool) -> Qwen35 {
    let model = moe ? Qwen35MoE(config) : Qwen35(config)
    model.languageModel.isGGUF = true
    return model
  }

  func prepareTarget(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    var target = checkpoint
    if config.isHeadless {
      // The base checkpoint stores text layers directly under language_model.
      target = try checkpoint.mapNames(
        using: .init([
          .replacePrefix("language_model.embed_tokens", with: "language_model.model.embed_tokens"),
          .replacePrefix("language_model.layers", with: "language_model.model.layers"),
          .replacePrefix("language_model.norm", with: "language_model.model.norm"),
        ])
      )
    }
    return try Qwen35CheckpointPolicy.prepareTarget(
      target,
      layout: .vision,
      tiedWordEmbeddings: config.tiedVocabularyHead
    )
  }
}
