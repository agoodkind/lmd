//
//  MLXServer+ModelLoading.swift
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
import MLXInferenceCore
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "MLXServerModelLoading")

extension MLXServer {
  private static let adapterDigestLength = 64

  func validateAdapter() throws {
    guard adapter != nil || adapterDigest != nil else { return }
    guard let adapter, adapter.hasPrefix("/"), let adapterDigest,
      adapterDigest.utf8.count == Self.adapterDigestLength,
      adapterDigest.allSatisfy(\.isHexDigit)
    else {
      throw ValidationError(
        "Provide --adapter with an absolute path and --adapter-digest with 64 hex digits.")
    }
    guard !audio, !streamExperts, !dflash, !mtp, draftModel == nil, specPrefillDraft == nil,
      coreMLPrefillPath == nil, exportPrefill == nil, !info
    else {
      throw ValidationError("Use LoRA with ordinary MLX text or vision generation.")
    }
  }

  func loadAdapter(into container: ModelContainer) async throws -> String? {
    try validateAdapter()
    guard let adapter, let adapterDigest else { return nil }
    let revision = try LocalLoRAAdapter.inspect(at: URL(fileURLWithPath: adapter), log: log)
    guard revision.digest == adapterDigest.lowercased() else {
      throw ValidationError("The LoRA adapter changed. Inspect the adapter and reload the model.")
    }
    guard case .directory(let target) = await container.configuration.id else {
      throw ValidationError("Use a local model checkpoint with a LoRA adapter.")
    }
    if target.pathExtension.lowercased() == "gguf", !target.hasDirectoryPath {
      try revision.validateGGUF(at: target)
    } else {
      try revision.validateTarget(directory: target)
    }
    try await container.perform { context in
      try revision.load(into: context.model)
    }
    return revision.digest
  }

  func loadMTPDrafter(
    target: ModelContainer,
    modelType: String?,
    loadedAsVision: Bool,
    gguf: URL?,
    downloader: any Downloader
  ) async throws -> MTPDrafterContainer? {
    guard mtp else { return nil }
    if turboKV || attentionFormat != nil,
      loadedAsVision || modelType.map(Qwen35MTPDraftModel.modelTypes.contains) != true
    {
      throw ValidationError("Compressed MTP requires an embedded Qwen text head.")
    }
    if let gguf {
      guard mtpAssistantModel == nil else {
        throw ValidationError(
          "GGUF MTP uses its embedded prediction layer. Remove --mtp-assistant-model.")
      }
      if loadedAsVision {
        return try GGUFVision.loadMTPDrafter(from: gguf)
      }
      return try GGUFModelInfo.loadMTPDrafter(from: gguf)
    }

    let qwen = modelType.map(Qwen35MTPDraftModel.modelTypes.contains) ?? false
    let gemma = gemmaAssistantTarget(modelType)
    guard qwen || gemma else {
      if mtpAssistantModel == nil {
        let supported = await target.perform { context in context.model is any MTPLanguageModel }
        guard supported else {
          throw ValidationError("The selected model does not support --mtp.")
        }
      }
      return nil
    }
    if gemma, !loadedAsVision || mtpAssistantModel == nil {
      throw ValidationError("Load a Gemma 4 vision-language target and a compatible MTP assistant.")
    }

    // Only the Qwen vision drafter needs multimodal rotary offsets.
    let factory =
      qwen && loadedAsVision ? MTPDrafterModelFactory.visionLanguage : MTPDrafterModelFactory.shared
    let loader = TransformersTokenizerLoader(modelId: model)
    let context: MTPDrafterContext
    if let mtpAssistantModel {
      context = try await factory.load(
        from: downloader,
        using: loader,
        configuration: resolveModelConfiguration(for: mtpAssistantModel))
    } else {
      let directory = try await target.modelDirectory
      context = try await factory.load(from: directory, using: loader)
    }
    return try await target.perform(nonSendable: context) { main, draft in
      try draft.model.validateCompatibility(with: main.model)
      return MTPDrafterContainer(context: draft)
    }
  }

  func ggufCheckpoint(at url: URL) throws -> (
    info: GGUFModelInfo, configuration: ModelConfiguration
  ) {
    try validateExpertOptions()
    guard !streamExperts || !dflash else {
      throw ValidationError("Use native Qwen4 safetensors for streamed DFlash2.")
    }
    guard !audio else { throw ValidationError("GGUF loading does not support audio.") }
    try validateVisionDFlash()
    let textDraft = dflash ? !vision : draftModel != nil
    guard !vision || !textDraft else {
      throw ValidationError("GGUF vision requires --dflash with a separate draft model.")
    }
    let includeVision = !streamExperts && !noVision && !textDraft && (!mtp || vision)
    let info = try GGUFModelInfo.inspect(
      url: url,
      includeVision: includeVision,
      streamExperts: streamExperts,
      includePrediction: streamExperts && mtp)
    try validateGGUF(info)
    var configuration = ModelConfiguration(directory: url)
    configuration.streamExperts = streamExperts
    return (info, configuration)
  }

  private func validateGGUF(_ info: GGUFModelInfo) throws {
    if streamExperts {
      guard ["qwen4exp", "qwen35moe"].contains(info.architecture), info.expertStreaming != nil
      else {
        throw ValidationError("Select a Qwen4 or Qwen3.5 MoE text GGUF for expert streaming.")
      }
    }
    if mtp {
      guard ["qwen35", "qwen35moe"].contains(info.architecture), info.mtpLayers == 1 else {
        throw ValidationError("--mtp requires a Qwen3.5 GGUF with an embedded prediction layer.")
      }
      guard draftModel == nil, mtpAssistantModel == nil else {
        throw ValidationError(
          "GGUF --mtp uses its embedded prediction layer. Remove the separate draft or assistant model."
        )
      }
    }
    if vision, dflash, info.architecture != "qwen35" {
      guard info.architecture == "qwen35moe",
        try Qwen35MoEDraft(target: info.configuration) != nil
      else {
        throw ValidationError("Select a compatible Qwen3.5 GGUF and projector for vision DFlash.")
      }
    }
    if vision, info.projectorURL == nil {
      throw ValidationError("Place a matching mmproj GGUF beside the selected language checkpoint.")
    }
  }

  func validateStreamedSafetensors(for architecture: ModelArchitectureInfo) throws {
    guard streamExperts else { return }
    if mtp, architecture.modelType != "qwen3_5_moe" {
      throw ValidationError(
        "Stream MTP experts from a Qwen3.5 MoE checkpoint with an embedded prediction head.")
    }
    switch architecture.modelType {
    case "qwen4_moe", "qwen4_moe_text":
      return
    case "qwen3_5_moe":
      guard !dflash, !turboKV || mtp, kvBits == nil, attentionFormat != .nvfp4 else {
        throw ValidationError(
          "Use native, BF16 or INT8 attention with Qwen3.5 experts, or TurboQuant with MTP.")
      }
    case "mimo_v2", "deepseek_v4":
      guard parallel == 1, !dflash, !turboKV, kvBits == nil, attentionFormat == nil,
        stateFormat == .fp32, recurrentSnapshot == .exact
      else {
        throw ValidationError("Use one native text slot with streamed MiMo or DeepSeek experts.")
      }
    default:
      throw ValidationError(
        "Select Qwen4 MoE, Qwen3.5 MoE, MiMo V2 or DeepSeek V4 text safetensors.")
    }
  }

  func checkedExperts(in container: ModelContainer, gguf: GGUFModelInfo?) async throws
    -> Qwen4ExpertStreaming?
  {
    guard streamExperts else { return nil }
    let active = await container.perform { context -> Qwen4ExpertStreaming? in
      guard (context.model as? any CheckedExpertModel)?.streamsExperts == true else { return nil }
      return (context.model as? Qwen4MoEModel)?.expertStreaming
        ?? (context.model as? MLXLLM.Qwen35Model)?.expertStreaming
        ?? (context.model as? MLXLLM.MiMoV2FlashModel)?.expertStreaming
        ?? (context.model as? DeepseekV4Model)?.expertStreaming
    }
    guard let storage = active else {
      throw ValidationError("The selected model did not activate expert streaming.")
    }
    if let gguf, gguf.expertStreaming != storage.reservation {
      throw ValidationError(
        "The GGUF expert memory requirements changed during loading. Reload the model.")
    }
    try storage.throwIfFailed()
    return storage
  }

  func validateD1Options() throws {
    guard !audio, !streamExperts, !ssdPrefetch, gpuLayers == nil, !preemption, parallel == 1,
      !mtp, !dflash, draftModel == nil, specPrefillDraft == nil, adapter == nil,
      coreMLPrefillPath == nil, !calibrate, !turboKV, kvBits == nil, attentionFormat == nil,
      activeKVDiskMB == nil, recurrentSnapshot == .exact, stateFormat == .fp32,
      promptCacheEntries == 1, promptCacheDiskMB == 0
    else {
      throw ValidationError("Use one D1 scoring slot without generation, cache or adapter options.")
    }
    guard (ctxSize ?? 1) > 0, (maxPromptTokens ?? 1) > 0, prefillSize > 0 else {
      throw ValidationError("Use positive D1 context, prompt and prefill limits.")
    }
  }

  func supportsContinuousBatching(
    _ container: ModelContainer, batchVision: Bool, audioEnabled: Bool
  ) async -> Bool {
    guard parallel > 1 || batchVision || preemption,
      !audioEnabled, !mtp, !dflash, draftModel == nil,
      coreMLPrefillPath == nil, specPrefillDraft == nil, activeKVDiskMB == nil
    else { return false }
    // The vision path already checked this container before opening its prompt cache.
    if batchVision { return stateFormat == .fp32 && attentionFormat != .nvfp4 }
    if turboKV, ctxSize != nil || kvBits != nil || preemption { return false }
    if kvBits != nil || turboKV {
      let dense = await container.perform { context in
        context.model is Qwen2Model || context.model is Qwen3Model || context.model is LlamaModel
      }
      guard dense else { return false }
    }
    return await ContinuousBatcher.supports(
      container, recurrentState: stateFormat, attentionFormat: attentionFormat)
  }

  func validateExpertOptions() throws {
    guard streamExperts else { return }
    guard parallel > 0, !preemption, !ssdPrefetch,
      !vision, !audio, dflash || draftModel == nil
    else {
      throw ValidationError(
        "Use positive text slot counts without preemption, prefetch or a standard draft.")
    }
    if mtp {
      guard mtpAssistantModel == nil, kvBits == nil, attentionFormat != .nvfp4, stateFormat == .fp32
      else {
        throw ValidationError(
          "Use the embedded Qwen3.5 MoE prediction head with native, BF16, INT8 or TurboQuant attention."
        )
      }
    }
    guard dflash else { return }
    guard noVision, draftModel != nil, !turboKV, kvBits == nil,
      activeKVDiskMB == nil, coreMLPrefillPath == nil,
      specPrefillDraft == nil, adapter == nil, gpuLayers == nil
    else {
      throw ValidationError(
        "Use a local Qwen4 DFlash2 draft with MLX text and an uncompressed indexer.")
    }
  }
}
