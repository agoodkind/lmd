//
//  MLXServer+Configuration.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels
import LMDServing
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "MLXServerConfiguration")

extension MLXServer {
  static let bytesPerMiB: Int64 = 1_048_576

  private struct Defaults {
    static let textLimit = 2_048
    static let textTemperature: Float = 0.6
    static let glmLimit = 4_096
    static let glmPenalty: Float = 1.1
    static let ocrLimit = 8_192
    static let text = Defaults(textLimit, textTemperature)
    static let glmOCR = Defaults(glmLimit, 0, glmPenalty)
    static let ocr = Defaults(ocrLimit, 0)
    static let flintTopP: Float = 0.95
    static let flintTopK = 20

    let maxTokens: Int
    let temperature: Float
    let repeatPenalty: Float?

    init(_ maximum: Int, _ temperature: Float, _ penalty: Float? = nil) {
      maxTokens = maximum
      self.temperature = temperature
      repeatPenalty = penalty
    }
  }

  private func defaults(
    for modelType: String?, generation: GenerationConfigFile?, deepseekOCR: Bool
  ) -> Defaults {
    switch modelType {
    case "flint":
      return Defaults(
        Defaults.textLimit, generation?.temperature ?? 1, generation?.repetitionPenalty)
    case "glm_ocr": return .glmOCR
    case "dots_ocr": return .ocr
    case _ where deepseekOCR: return .ocr
    default: return .text
    }
  }

  private func limits(for target: ModelContainer?, flint: Bool, fallback: Int?) async -> (
    GenerationConfigFile?, Int?
  ) {
    guard let target else { return (nil, fallback) }
    if flint {
      let generation = await target.configuration.generationConfig
      let limit = await target.perform { context in
        (context.model as? FlintModel)?.configuration.maxPositionEmbeddings
      }
      return (generation, limit)
    }
    guard dflash else { return (nil, fallback) }
    let limit = await target.perform { context in
      Self.qwen35DraftTarget(context.model)?.maxPositionEmbeddings
        ?? (context.model as? Qwen4ExpModel)?.dflash2ContextLength
        ?? (context.model as? Qwen4ExpModel)?.explicitNativeDFlash2ContextLength
        ?? (context.model as? Inkling2)?.config.textConfiguration.modelMaxLength
    }
    return (nil, limit)
  }

  func serverConfig(
    loadedAsVision: Bool,
    mtpDrafter: MTPDrafterContainer?,
    experts: Qwen4ExpertStreaming? = nil,
    target: ModelContainer? = nil,
    sparse: SpecPrefill? = nil,
    modelType: String? = nil,
    deepseekOCRLimit: Int? = nil,
    glm4vLimit: Int? = nil,
    indexedTextLimit: Int? = nil,
    inklingContextLimit: Int? = nil,
    qwen3OmniContextLimit: Int? = nil
  ) async -> ServerConfig {
    let flint = modelType == "flint"
    let fallback =
      deepseekOCRLimit ?? glm4vLimit ?? indexedTextLimit ?? inklingContextLimit
      ?? qwen3OmniContextLimit
    let (generation, modelLimit) = await limits(for: target, flint: flint, fallback: fallback)
    let defaults = defaults(
      for: modelType, generation: generation, deepseekOCR: deepseekOCRLimit != nil)
    let indexed = await target?.perform { context in
      context.model is Qwen4MoEModel || context.model is Qwen4MoE
        || context.model is Qwen4ExpModel
    }
    let maximumBlock = await mtpDrafter?.perform { $0.model.maximumBlockSize }
    let width = maximumBlock.map { min(numMtpTokens, $0 - 1) } ?? numMtpTokens
    return ServerConfig(
      modelId: model,
      maxTokens: maxTokens ?? defaults.maxTokens,
      ctxSize: modelLimit.map { min($0, ctxSize ?? $0) } ?? sparse?.targetLimit ?? ctxSize,
      temp: temp ?? defaults.temperature,
      topP: topP ?? generation?.topP ?? (flint ? Defaults.flintTopP : 1),
      topK: topK ?? generation?.topK ?? (flint ? Defaults.flintTopK : nil),
      minP: minP ?? generation?.minP,
      repeatPenalty: repeatPenalty ?? defaults.repeatPenalty,
      thinking: flint || thinking,
      thinkingBudget: thinkingBudget,
      maxPromptTokens: maxPromptTokens,
      generationPromptLimit: generationPromptLimit,
      promptCacheEntries: promptCacheEntries,
      tokenEcho: !noTokenEcho,
      isVision: loadedAsVision,
      deepseekOCR: deepseekOCRLimit != nil,
      unlimitedOCR: modelType == "unlimited_ocr",
      indexedTextFamily: Self.indexedTextFamily(modelType),
      deepseekV41: Self.isDeepSeekV41(modelType),
      glm4v: glm4vLimit != nil,
      inkling: inklingContextLimit != nil,
      qwen3Omni: qwen3OmniContextLimit != nil,
      flint: flint,
      prefillSize: prefillSize,
      turboKV: turboKV,
      turboKVPrecision: turboKVBits ?? .three,
      kvBits: kvBits,
      stateFormat: stateFormat,
      attentionFormat: attentionFormat,
      activeDisk: activeKVDiskMB.map { budget in
        ActiveAttentionDisk(quotaBytes: Int64(budget) * Self.bytesPerMiB)
      },
      mtp: mtp,
      numMtpTokens: width,
      mtpAssistantModel: mtpAssistantModel,
      mtpDrafter: mtpDrafter,
      streamExperts: streamExperts,
      experts: experts,
      indexedAttention: indexed == true || indexedTextLimit != nil,
      sparse: sparse,
      defaultReasoningEffort: defaultReasoningEffort,
      reasoningEffort: reasoningEffort
    )
  }
}
