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
  func activeAttentionCache(
    store: any ActiveAttentionStorage,
    parameters: GenerateParameters
  ) throws -> [KVCache] {
    try validateActiveAttentionModel(self)
    _ = try parameters.kvCachePlan()
    return store.makeLayers(for: self)
  }
}
