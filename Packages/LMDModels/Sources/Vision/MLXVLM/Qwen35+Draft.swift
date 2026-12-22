//
//  Qwen35+Draft.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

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
