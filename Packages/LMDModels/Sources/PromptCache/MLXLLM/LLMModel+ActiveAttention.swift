//
//  LLMModel+ActiveAttention.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

public func validateActiveAttentionModel(_ model: any LanguageModel) throws {
  guard
    type(of: model) == Qwen2Model.self || type(of: model) == Qwen3Model.self
      || type(of: model) == LlamaModel.self,
    let target = model as? any KVCacheDimensionProvider, !target.kvHeads.isEmpty,
    target.kvHeads.allSatisfy({ $0 > 0 })
  else {
    throw ModelFactoryError.invalidConfiguration(
      "Select Qwen2, Qwen3 or Llama for active SSD attention."
    )
  }
  if let llama = model as? LlamaModel, let type = llama.configuration.modelType, type != "llama" {
    throw ModelFactoryError.invalidConfiguration(
      "Select a Llama checkpoint for active SSD attention."
    )
  }
  if let qwen = model as? Qwen3Model, qwen.configuration.layerTypes.contains(.slidingAttention) {
    throw ModelFactoryError.invalidConfiguration(
      "Active SSD attention cannot use Qwen3 sliding windows."
    )
  }
}

// MARK: - LLMModel

extension LLMModel where Self: KVCacheDimensionProvider {
  func requestedAttentionCache(_ parameters: GenerateParameters?) throws -> [KVCache]? {
    guard let parameters else { return nil }
    if let store = parameters.activeAttention {
      try validateActiveAttentionModel(self)
      _ = try parameters.kvCachePlan()
      return store.makeLayers(for: self)
    }
    guard let format = parameters.attentionFormat, !(self is LlamaModel) else { return nil }
    if let qwen = self as? Qwen3Model, qwen.configuration.layerTypes.contains(.slidingAttention) {
      throw ModelFactoryError.invalidConfiguration(
        "Use the native cache for Qwen3 sliding windows.")
    }
    return try kvHeads.map { heads in
      try format.denseLayer(heads: heads, start: kvCacheStart, parameters: parameters)
    }
  }
}

// MARK: - FullAttentionModel

protocol FullAttentionModel: LLMModel, KVCacheDimensionProvider {}

// MARK: - FullAttentionModel

extension FullAttentionModel {
  // Qwen3 can use sliding windows and creates its own cache for those layers.
  func fullAttentionCache(_ parameters: GenerateParameters?) throws -> [KVCache] {
    try requestedAttentionCache(parameters)
      ?? kvHeads.map { _ in try makeAttentionKVCache(parameters: parameters, start: kvCacheStart) }
  }
}

// MARK: - LlamaModel

extension LlamaModel: FullAttentionModel {
  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try fullAttentionCache(parameters)
  }
}

// MARK: - Qwen2Model

extension Qwen2Model: FullAttentionModel {
  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try fullAttentionCache(parameters)
  }
}
