//
//  Qwen35+Checkpoint.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon
import MLXNN

extension Qwen35 {
  public var usesGGUFWeights: Bool { languageModel.isGGUF }

  public func loadGGUFWeights(
    language: (Module) throws -> Void, vision: (Module) throws -> Void
  ) throws {
    languageModel.isGGUF = true
    try language(languageModel)
    try vision(self.vision())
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
      tiedWordEmbeddings: !config.isHeadless && config.textConfiguration.tieWordEmbeddings
    )
  }
}
