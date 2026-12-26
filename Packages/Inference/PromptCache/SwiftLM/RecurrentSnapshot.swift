//
//  RecurrentSnapshot.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import LMDModels
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "RecurrentSnapshot")

extension RecurrentSnapshot {
  func validate(model: any LanguageModel, stateFormat: RecurrentStatePrecision = .fp32) throws {
    guard self == .int8 || stateFormat == .bf16 else { return }
    var parameters = GenerateParameters()
    parameters.recurrentState = stateFormat
    let cache = try model.newCache(parameters: parameters)
    guard
      cache.allSatisfy({ layer in
        !layer.recurrentPromptState || (layer as? ArraysCache)?.recurrentState == stateFormat
      })
    else {
      throw ValidationError("The model does not support the selected recurrent state precision.")
    }
    if model is Qwen4MoEModel || model is Qwen4MoEVisionModel, Qwen4PromptState(cache) != nil {
      return
    }

    // Jamba also creates MambaCache entries, but its second slot has three dimensions.
    let gatedDelta = RecurrentBatchLayer.supports(model) || isQwenHybridVLM(model)
    if model is Qwen3NextModel, self == .int8 {
      throw ValidationError("Use exact recurrent snapshots for Qwen3-Next.")
    }
    guard gatedDelta, cache.contains(where: { type(of: $0) == MambaCache.self }),
      cache.allSatisfy({ layer in
        type(of: layer) == MambaCache.self || type(of: layer) == KVCacheSimple.self
          || type(of: layer) == RotatingKVCache.self
      })
    else {
      throw ValidationError(
        "Select a supported model with gated delta state for this recurrent format.")
    }
  }
}
