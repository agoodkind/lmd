//
//  Qwen35+Draft.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

extension Qwen35: MTPPromptProjectionModel, MTPTokenwiseVerificationModel {
  public static let layerCaptureKey = LMOutput.Key<(MLXArray, Int) -> Void>("qwen35.layerCapture")

  package var requiresTokenwiseGreedyVerification: Bool {
    usesGGUFWeights && config.textConfiguration.mtpNumHiddenLayers == 1
  }

  public func draftEmbeddings(_ tokens: MLXArray) -> MLXArray {
    languageModel.model.embedTokens(tokens)
  }

  public func draftLogits(_ hidden: MLXArray) -> MLXArray {
    languageModel.lmHead?(hidden) ?? languageModel.model.embedTokens.asLinear(hidden)
  }
}

// MARK: - Qwen35GenerationStep

struct Qwen35GenerationStep {
  let emitDrafterState: Bool
  let normalizeAfter: Bool
  let projectPrompt: Bool
  private let lastTokenOnly: Bool

  init(state: inout LMOutput.State, lastTokenOnly: Bool, promptTailOnly: Bool) {
    emitDrafterState = state[mtpEmitFlagKey] ?? false
    normalizeAfter = emitDrafterState && state[mtpTokenwiseVerificationKey] != true
    if emitDrafterState {
      projectPrompt = lastTokenOnly && state[mtpPromptProjectionKey] == true
    } else {
      projectPrompt = promptTailOnly
    }
    self.lastTokenOnly = lastTokenOnly
    state[mtpTokenwiseVerificationKey] = nil
    state[mtpPromptProjectionKey] = nil
  }

  func projectionInput(
    _ hidden: MLXArray, model: Qwen35Language.LanguageModel, hasPixels: Bool
  ) -> MLXArray {
    let projection: Module = model.lmHead ?? model.model.embedTokens
    if projectPrompt {
      return promptVocabularyProjectionInput(
        hidden,
        projection: projection,
        vocabularySize: model.textConfig.vocabularySize,
        evaluateBeforeCast: model.isGGUF && hasPixels)
    }
    if lastTokenOnly, !emitDrafterState {
      return quantizedVocabularyProjectionInput(hidden, projection: projection)
    }
    return hidden
  }
}
