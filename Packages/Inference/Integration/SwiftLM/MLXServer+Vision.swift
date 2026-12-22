//
//  MLXServer+Vision.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import LMDModels
import LMDServing
import MLXInferenceCore
import MLXLMCommon

private let log = AppLogger.logger(category: "MLXServerVision")

extension MLXServer {
  func gemmaAssistantTarget(_ type: String?) -> Bool {
    type == "gemma4" || type == "gemma4_unified"
  }

  static func isDeepSeekV41(_ type: String?) -> Bool {
    type == "deepseek_v41" || type == "deepseek_v41_text"
  }

  static func indexedTextFamily(_ type: String?) -> String? {
    switch type {
    case "deepseek_v41", "deepseek_v41_text": "DeepSeek V4.1 Flash"
    case "deepseek_v4": "DeepSeek V4"
    case "glm5_next", "glm5_next_text": "GLM-5.3 Flash"
    case "minimax_m3", "minimax_m3_vl": "MiniMax M3"
    case "kimi_k3": "Kimi K3"
    case "kimi_k31": "Kimi K3.1"
    default: nil
    }
  }

  func autoSelectVision(for architecture: ModelArchitectureInfo) throws -> Bool {
    if architecture.modelType == Qwen3OmniChatAdmission.modelType {
      return try omniVision(architecture)
    }
    if architecture.inklingContextLimit != nil {
      return try inklingVision()
    }
    if architecture.modelType == "inkling2_loop", dflash {
      return try inklingDraftVision(architecture)
    }
    if let family = Self.indexedTextFamily(architecture.modelType) {
      return try indexedVision(architecture, family: family)
    }
    if vision, dflash {
      try validateVisionDFlash()
      guard architecture.supportsVision, let type = architecture.modelType,
        ["qwen3_5", "qwen3_8", "qwen35", "qwen3_5_moe", "qwen35moe"].contains(type)
      else {
        throw ValidationError(
          "Select a compatible Qwen3.5 or Qwen3.8 vision checkpoint for DFlash.")
      }
      return true
    }
    if architecture.modelType == "flint" {
      return try flintVision()
    }
    return try checkpointVision(architecture)
  }

  private func omniVision(_ architecture: ModelArchitectureInfo) throws -> Bool {
    guard architecture.qwen3OmniContextLimit != nil, architecture.supportsVision,
      architecture.processorClass == Qwen3OmniChatAdmission.processorClass, !vision || !noVision
    else {
      throw ValidationError("Select a compatible local Qwen3 Omni Thinker checkpoint.")
    }
    guard parallel == 1, !preemption, adapter == nil, !streamExperts, !ssdPrefetch,
      !mtp, !dflash, draftModel == nil, specPrefillDraft == nil,
      coreMLPrefillPath == nil, exportPrefill == nil,
      !turboKV, !bf16KV, !int8KV, !nvfp4KV, kvBits == nil,
      attentionFormat == nil, activeKVDiskMB == nil, stateFormat == .fp32,
      recurrentSnapshot == .exact, promptCacheEntries == 1, promptCacheDiskMB == 0,
      (ctxSize ?? 1) > 0, prefillSize > 0
    else {
      throw ValidationError("Use one Qwen3 Omni Thinker slot with native caches.")
    }
    return !noVision
  }

  private func inklingVision() throws -> Bool {
    guard !noVision, !streamExperts, !preemption, parallel == 1, adapter == nil,
      !mtp, !dflash, draftModel == nil, coreMLPrefillPath == nil, exportPrefill == nil,
      specPrefillDraft == nil, stateFormat == .fp32, attentionFormat == nil,
      !turboKV, kvBits == nil, activeKVDiskMB == nil, recurrentSnapshot == .exact,
      promptCacheEntries == 1, promptCacheDiskMB == 0,
      (ctxSize ?? 1) > 0, prefillSize > 0
    else {
      throw ValidationError(
        "Use one native Inkling slot with its multimodal checkpoint and native caches.")
    }
    return true
  }

  private func inklingDraftVision(_ architecture: ModelArchitectureInfo) throws -> Bool {
    guard !vision || architecture.supportsVision, !audio, !mtp, !preemption,
      !streamExperts, parallel == 1, adapter == nil, coreMLPrefillPath == nil,
      exportPrefill == nil, specPrefillDraft == nil, stateFormat == .fp32,
      attentionFormat == nil, !turboKV, kvBits == nil, activeKVDiskMB == nil,
      recurrentSnapshot == .exact, promptCacheEntries == 1, promptCacheDiskMB == 0,
      (ctxSize ?? 1) > 0, prefillSize > 0
    else {
      throw ValidationError(
        "Use one native Inkling DFlash2 slot without adapters, compression or snapshots.")
    }
    return vision
  }

  private func indexedVision(_ architecture: ModelArchitectureInfo, family: String) throws -> Bool {
    let compatible: Bool
    switch architecture.modelType {
    case "glm5_next": compatible = architecture.processorClass == "Glm5NextProcessor"
    case "minimax_m3_vl": compatible = architecture.processorClass == "MiniMaxM3VLProcessor"
    case "deepseek_v41": compatible = architecture.processorClass == "DeepseekV41VisionProcessor"
    default: compatible = false
    }
    let media = compatible && architecture.supportsVision && !noVision
    guard !vision || media else {
      throw ValidationError("Select a compatible \(family) vision checkpoint and tokenizer.")
    }
    guard !audio, !streamExperts || architecture.modelType == "deepseek_v4",
      !mtp, !dflash, draftModel == nil,
      coreMLPrefillPath == nil, exportPrefill == nil, specPrefillDraft == nil
    else {
      throw ValidationError("Use ordinary MLX decoding with \(family).")
    }
    guard !turboKV, kvBits == nil, attentionFormat == nil, activeKVDiskMB == nil,
      recurrentSnapshot == .exact, stateFormat == .fp32,
      promptCacheEntries == 1, promptCacheDiskMB == 0
    else {
      throw ValidationError("Use native \(family) caches without prompt snapshots.")
    }
    guard (ctxSize ?? 1) > 0, prefillSize > 0, parallel > 0 else {
      throw ValidationError("Use positive context, prefill and parallel slot sizes.")
    }
    return media
  }

  private func flintVision() throws -> Bool {
    guard !vision, !audio, !streamExperts, !preemption, !mtp, draftModel == nil || dflash,
      coreMLPrefillPath == nil, exportPrefill == nil, specPrefillDraft == nil
    else {
      throw ValidationError("Use ordinary MLX text generation or a Flint DFlash2 draft.")
    }
    if dflash {
      guard parallel == 1, adapter == nil, kvBits == nil,
        promptCacheEntries == 1, promptCacheDiskMB == 0
      else {
        throw ValidationError(
          "Flint DFlash2 requires one native KV slot without adapters or prompt snapshots.")
      }
    }
    guard !turboKV, attentionFormat == nil, activeKVDiskMB == nil,
      stateFormat == .fp32, recurrentSnapshot == .exact
    else {
      throw ValidationError("Flint supports native KV and affine KV on full-attention layers.")
    }
    if let ctxSize, ctxSize <= 0 { throw ValidationError("Set a positive --ctx-size for Flint.") }
    return false
  }

  private func checkpointVision(_ architecture: ModelArchitectureInfo) throws -> Bool {
    if architecture.modelType == "glm4v_moe", !architecture.isGlm4VMoE {
      throw ValidationError(
        "Use an unfused floating-point GLM-4.5V checkpoint and its image processor.")
    }
    if architecture.modelType == "glm4v", !architecture.isGlm4V {
      throw ValidationError("Select a dense Glm4vForConditionalGeneration image checkpoint.")
    }
    let unlimitedOCR = architecture.modelType == "unlimited_ocr"
    if unlimitedOCR {
      guard architecture.isDeepseekOCR, parallel == 1, adapter == nil, !ssdPrefetch,
        !bf16KV, !int8KV, recurrentSnapshot == .exact, promptCacheEntries == 1
      else {
        throw ValidationError("Use one native MLX generation slot for Unlimited-OCR base mode.")
      }
    }
    if architecture.isDeepseekOCR || architecture.isGlm4V || architecture.isGlm4VMoE {
      let family =
        unlimitedOCR ? "Unlimited-OCR" : (architecture.isDeepseekOCR ? "DeepSeek-OCR" : "GLM-4V")
      guard !noVision, !audio, !streamExperts, !preemption, draftModel == nil, !mtp, !dflash,
        coreMLPrefillPath == nil, exportPrefill == nil, specPrefillDraft == nil,
        !calibrate || architecture.isGlm4V
      else {
        throw ValidationError("\(family) requires vision with ordinary image generation.")
      }
      guard !turboKV, kvBits == nil, attentionFormat == nil, activeKVDiskMB == nil,
        promptCacheDiskMB == 0, stateFormat == .fp32
      else {
        throw ValidationError("\(family) requires its native cache without disk snapshots.")
      }
      if let ctxSize, ctxSize < 1 {
        throw ValidationError("Set a positive --ctx-size for \(family).")
      }
      return true
    }
    return try generationVision(architecture)
  }

  private func generationVision(_ architecture: ModelArchitectureInfo) throws -> Bool {
    if streamExperts { return false }
    if activeKVDiskMB != nil, architecture.supportsVision, !noVision {
      throw ValidationError("Select the text model with --no-vision for --active-kv-disk-mb.")
    }
    if bf16KV || int8KV || kvBits != nil || turboKV, architecture.supportsVision, !noVision, !dflash
    {
      guard let type = architecture.modelType, ["qwen2_5_vl", "qwen3_vl"].contains(type),
        !mtp, draftModel == nil, !audio, !preemption
      else {
        throw ValidationError("Use Qwen2.5-VL or Qwen3-VL for compressed vision attention.")
      }
    }
    if mtp, gemmaAssistantTarget(architecture.modelType) {
      guard mtpAssistantModel != nil, !noVision else {
        throw ValidationError(
          "Gemma 4 MTP requires --mtp-assistant-model and the vision-language target.")
      }
      return true
    }
    // A Qwen checkpoint can include vision weights even when the caller requests text speculation.
    return !audio && architecture.supportsVision && draftModel == nil && specPrefillDraft == nil
      && !dflash && !mtp && !noVision
  }
}
