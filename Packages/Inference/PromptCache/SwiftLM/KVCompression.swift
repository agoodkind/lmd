//
//  KVCompression.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import LMDModels
import LMDServing
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "KVCompression")

func validateKVCompression(_ bits: Int?, model: any LanguageModel.Type, contextLength: Int? = nil)
  throws
{
  guard let bits else { return }
  if model == DeepseekV4Model.self || model == DeepseekV41Model.self
    || model == MiniMaxM3Model.self || model == MiniMaxM3VL.self
    || model == GLM5NextModel.self || model == GLM5NextVision.self
    || model == KimiK3TextModel.self
  {
    throw DecodingError.dataCorrupted(
      .init(
        codingPath: [ChatCompletionRequest.CodingKeys.kvBits],
        debugDescription: "The model manages its own indexed history. Omit kv_bits."))
  }
  let fourBits = 4
  let eightBits = 8
  guard bits == fourBits || bits == eightBits, contextLength == nil else {
    throw DecodingError.dataCorrupted(
      .init(
        codingPath: [ChatCompletionRequest.CodingKeys.kvBits],
        debugDescription: "Use kv_bits 4 or 8 without a rotating context window."))
  }
  if model == Qwen4MoEModel.self || model == Qwen4MoEVisionModel.self || model == Qwen4MoE.self {
    throw DecodingError.dataCorrupted(
      .init(
        codingPath: [ChatCompletionRequest.CodingKeys.kvBits],
        debugDescription: "Qwen4 requires uncompressed indexer history. Omit kv_bits."))
  }
}

func validateAffineDefault(_ bits: Int, model: any LanguageModel, persist: Bool = false) throws {
  try validateKVCompression(bits, model: type(of: model))
  let parameters = GenerateParameters(kvBits: bits)
  if persist {
    let cache = try model.newCache(parameters: parameters)
    guard !(model is any VLMModel) || model is any BatchedVisionDecoder,
      !model.capabilities.contains(.blockDiffusion),
      AffinePromptLayout(cache: cache, bits: bits) != nil
    else {
      throw ValidationError(
        "Disk reuse with --kv-bits requires a text model that starts every layer in affine format.")
    }
    return
  }
  let status = try model.cacheStatus(parameters: parameters)
  if status.compressedLayerCount > 0 { return }
  // Deferred layers expose their head dimensions only after the first prefill.
  if status.pendingLayerCount > 0 {
    if let provider = model as? any KVCacheDimensionProvider,
      case .compressed = provider.kvCacheStart
    {
      throw ValidationError("Affine KV compression requires head dimensions divisible by 32.")
    }
    return
  }
  throw ValidationError("This model lacks an eligible attention cache. Omit --kv-bits.")
}

func validateKVCompression(_ bits: Int?, container: ModelContainer, contextLength: Int?)
  async throws
{
  guard bits != nil else { return }
  try await container.perform { context in
    try validateKVCompression(bits, model: type(of: context.model), contextLength: contextLength)
  }
}
