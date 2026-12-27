//
//  Qwen4PromptState.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import LMDModels
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "Qwen4PromptState")

extension LanguageModel {
  /// Only text requests can reuse a Qwen4 prompt without the image position offsets.
  var streamedVisionDecoder: Qwen4MoEModel? {
    guard let vision = self as? Qwen4MoEVisionModel, vision.expertStreaming != nil else {
      return nil
    }
    return vision.language
  }

  var usesQwen4VisionTurns: Bool {
    self is Qwen4MoE || streamedVisionDecoder != nil
  }
}

func configureAttentionCache(
  _ format: AttentionCacheFormat, model: any LanguageModel, dflash: Bool = false
) throws {
  log.info("attention.configuring format=\(format.rawValue, privacy: .public)")
  try StoredAttentionCache.register()
  if let target = model as? Qwen4MoEModel {
    try target.enableAttentionCache(format)
    return
  }
  guard format != .nvfp4, !dflash else {
    throw ValidationError("NVFP4 and DFlash2 require a Qwen4 MoE text model.")
  }
  guard
    model is Qwen2Model || model is Qwen3Model || RecurrentBatchLayer.supports(model)
      || model is any BatchedVisionDecoder
  else {
    throw ValidationError("Select a compatible Qwen model for stored attention.")
  }
  var parameters = GenerateParameters()
  parameters.attentionFormat = format
  let layers = try model.newCache(parameters: parameters)
  let attention = layers.filter { !$0.recurrentPromptState }
  guard !attention.isEmpty,
    attention.allSatisfy({ ($0 as? StoredAttentionCache)?.format == format })
  else {
    throw ValidationError(
      "Every attention layer must support \(format.rawValue) without a rotating window.")
  }
}

// MARK: - Qwen4PromptState

/// Qwen4 indexes attention with a second cache. A fresh CacheList
/// cannot infer child sizes from its empty arrays, so restore each child directly.
struct Qwen4PromptState {
  let layers: [KVCache]
  private let indexed: [CacheList]
  private let recurrent: [Qwen4RecurrentCache]

  init?(_ cache: [KVCache]) {
    var cacheLayers: [KVCache] = []
    var indexCaches: [CacheList] = []
    var recurrentCaches: [Qwen4RecurrentCache] = []
    var hasRecurrentState = false
    for layer in cache {
      if let state = layer as? Qwen4RecurrentCache {
        guard !state.isArmed else { return nil }
        cacheLayers.append(state)
        recurrentCaches.append(state)
        hasRecurrentState = true
      } else if type(of: layer) == MambaCache.self {
        cacheLayers.append(layer)
        hasRecurrentState = true
      } else if let pair = layer as? CacheList, pair.metaState.first == "2",
        PromptCache.supportsReply([pair[0]], allowStored: true)
      {
        if PromptCache.supportsReply([pair[1]]) {
          cacheLayers += [pair[0], pair[1]]
        } else if let indexer = IndexerPromptLayer(pair[1]) {
          cacheLayers += [pair[0], indexer]
        } else {
          return nil
        }
        indexCaches.append(pair)
      } else {
        return nil
      }
    }
    guard hasRecurrentState, !indexCaches.isEmpty else { return nil }
    self.layers = cacheLayers
    self.indexed = indexCaches
    self.recurrent = recurrentCaches
  }

  func synchronize(position: Int) {
    for pair in indexed { pair.offset = position }
    for state in recurrent {
      state.clearTransients()
      state.offset = position
    }
  }
}
