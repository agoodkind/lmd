//
//  MLXServer+Checkpoint.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import DFlash
import LMDModels
import LMDServing
import MLXInferenceCore
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "MLXServerCheckpoint")

extension MLXServer {
  static func indexedTextLimit(in container: ModelContainer, modelType: String?) async throws
    -> Int?
  {
    guard let family = indexedTextFamily(modelType) else { return nil }
    return try await container.perform { context -> Int in
      let model = context.model
      if let vision = model as? GLM5NextVision { return vision.maxPositionEmbeddings }
      if let text = model as? GLM5NextModel { return text.maxPositionEmbeddings }
      if let vision = model as? MiniMaxM3VL {
        return vision.configuration.text.maxPositionEmbeddings
      }
      if let text = model as? MiniMaxM3Model { return text.configuration.maxPositionEmbeddings }
      if let text = model as? DeepseekV41Model { return text.maxPositionEmbeddings }
      if let limit = VLMModelFactory.deepseekV41VisionContextLimit(for: model) { return limit }
      if let text = model as? DeepseekV4Model { return text.maxPositionEmbeddings }
      if let text = model as? KimiK3TextModel { return text.maxPositionEmbeddings }
      throw ValidationError("Load converted \(family) text weights.")
    }
  }

  static func glm4vLimit(in container: ModelContainer, architecture: ModelArchitectureInfo)
    async throws -> Int?
  {
    guard architecture.isGlm4V || architecture.isGlm4VMoE else { return nil }
    return try await container.perform { context -> Int in
      guard let model = context.model as? Glm4V else {
        throw ValidationError("Load the GLM-4V image model matching this checkpoint.")
      }
      return model.maxPositionEmbeddings
    }
  }

  static func deepseekOCRLimit(in container: ModelContainer, architecture: ModelArchitectureInfo)
    async throws -> Int?
  {
    guard architecture.isDeepseekOCR else { return nil }
    return try await container.perform { context -> Int in
      if let limit = DeepseekOCR2VisionConfiguration.contextLimit(for: context.model) {
        return limit
      }
      guard let model = context.model as? DeepseekOCR else {
        throw ValidationError("Load the DeepSeek-OCR vision model for this checkpoint.")
      }
      return model.config.maxPositionEmbeddings
    }
  }

  static func draftTarget(for model: any MLXLMCommon.LanguageModel) -> (any DFlashTargetModel)? {
    if let inkling = model as? Inkling2 { return Inkling2DFlashTarget(inkling) }
    if let vision = model as? MLXVLM.Qwen35 { return Qwen35VisionDFlashTarget(vision) }
    if let flashNext = model as? Qwen4ExpModel { return Qwen4ExpDFlashTarget(flashNext) }
    return model as? any DFlashTargetModel
  }

  func configureAttention(in container: ModelContainer) async throws {
    if inference.activeKVDiskMB != nil {
      try await container.perform { context in
        try validateActiveAttentionModel(context.model)
      }
    }
    if let attentionFormat = inference.attentionFormat {
      let hasDraft = dflash
      try await container.perform { context in
        try configureAttentionCache(attentionFormat, model: context.model, dflash: hasDraft)
      }
    }
  }

  func validateDecisionOptions(audioEnabled: Bool, speculativeDecodingRequested: Bool) throws {
    guard !audioEnabled, !speculativeDecodingRequested, inference.coreMLPrefillPath == nil,
      inference.adapter == nil,
      !turboKV, inference.kvBits == nil, !streamExperts, inference.attentionFormat == nil,
      inference.activeKVDiskMB == nil,
      inference.recurrentSnapshot == .exact, inference.stateFormat == .fp32
    else {
      throw ValidationError("Use decision models without generation options or adapters.")
    }
  }

  func validateGenerationCache(in container: ModelContainer) async throws {
    if inference.stateFormat == .bf16 || inference.recurrentSnapshot == .int8 {
      let precision = inference.stateFormat
      let snapshot = inference.recurrentSnapshot
      try await container.perform { context in
        try snapshot.validate(model: context.model, stateFormat: precision)
      }
    }
    if let kvBits = inference.kvBits {
      let persist = inference.promptCacheDiskMB > 0
      try await container.perform { context in
        try validateAffineDefault(kvBits, model: context.model, persist: persist)
      }
    }
  }
}
