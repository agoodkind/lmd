//
//  MLXServer+ServerOptions.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import MLXInferenceCore

private let log = AppLogger.logger(category: "MLXServerServerOptions")

private enum OptionLimit {
  static let bytesPerMiB = 1_048_576
  static let maxMiB = Int.max / bytesPerMiB
  static let draftTokens = 1...4
  static let fourBits = 4
  static let eightBits = 8
  static let bitWidths = [fourBits, eightBits]
}

// MARK: - MLXServer

extension MLXServer {
  var usesNativeCache: Bool {
    !turboKV && inference.kvBits == nil && inference.attentionFormat == nil
      && inference.activeKVDiskMB == nil && inference.recurrentSnapshot == .exact
      && inference.stateFormat == .fp32 && promptCacheEntries == 1
      && inference.promptCacheDiskMB == 0
  }

  func validateGenerationOptions() throws {
    try validateAdapter()
    try validateActiveStorage()
    try validateStoredAttention()
    try validateCompression()
    try validatePrefill()
    try validateDrafts()
    try validatePrediction()
    try validateSnapshots()
  }

  private func validateActiveStorage() throws {
    if let generationPromptLimit = inference.generationPromptLimit, generationPromptLimit < 1 {
      throw ValidationError("Use a positive --generation-prompt-limit.")
    }
    if let activeKVDiskMB = inference.activeKVDiskMB {
      guard (1...OptionLimit.maxMiB).contains(activeKVDiskMB) else {
        throw ValidationError("--active-kv-disk-mb requires a positive MiB quota.")
      }
      guard !inference.preemption, !vision, !audio, !streamExperts, !ssdPrefetch,
        !mtp, !dflash, draftModel == nil || OptionLimit.draftTokens.contains(numDraftTokens),
        inference.usesDefaultPrefill, !info
      else {
        throw ValidationError(
          "Use active disk KV storage with ordinary text or one to four draft proposals.")
      }
      guard inference.attentionFormat == nil, inference.kvBits == nil, !turboKV,
        inference.stateFormat == .fp32,
        inference.recurrentSnapshot == .exact, inference.promptCacheDiskMB == 0
      else {
        throw ValidationError(
          "Use active disk KV storage without other cache formats or saved disk prompts.")
      }
      if let ctxSize, ctxSize < 1 {
        throw ValidationError("Use a positive --ctx-size for active disk KV storage.")
      }
    }
  }

  private func validateStoredAttention() throws {
    if inference.bf16KV || inference.int8KV {
      guard inference.bf16KV != inference.int8KV, !inference.nvfp4KV, !turboKV,
        inference.kvBits == nil
      else {
        throw ValidationError(
          "Select one attention cache format without additional KV compression.")
      }
      let pairedDraft = inference.promptCacheDiskMB > 0
      let embedded = mtpAssistantModel == nil && inference.stateFormat == .fp32
      guard !vision || (!mtp && !dflash && draftModel == nil),
        !audio, !mtp || embedded, !info, inference.usesDefaultPrefill,
        draftModel == nil || dflash || pairedDraft, !inference.preemption || dflash
      else {
        throw ValidationError(
          "Use stored attention with text, serial Qwen MTP, Qwen4 DFlash2, or paired Qwen2 disk snapshots."
        )
      }
    }
    if inference.nvfp4KV {
      guard inference.kvBits == nil, !turboKV, !mtp, !audio, !vision, inference.usesDefaultPrefill,
        draftModel == nil || dflash
      else {
        throw ValidationError(
          "Use --nvfp4-kv with Qwen4 MoE text or DFlash2, without other KV compression.")
      }
    }
  }

  private func validateCompression() throws {
    if let kvBits = inference.kvBits {
      guard OptionLimit.bitWidths.contains(kvBits) else {
        throw ValidationError("Use --kv-bits 4 or 8.")
      }
      guard !turboKV, ctxSize == nil, !inference.preemption, !streamExperts, !audio,
        !dflash, !mtp, !vision || draftModel == nil, inference.usesDefaultPrefill, !info
      else {
        throw ValidationError(
          "Use --kv-bits with ordinary unbounded MLX text generation and without TurboQuant.")
      }
    }
    if inference.turboKVBits != nil {
      guard ctxSize == nil, !inference.preemption, !streamExperts || mtp, !audio, !dflash,
        !vision || draftModel == nil
      else {
        throw ValidationError(
          "Use --turbo-kv-bits with ordinary text generation and no context cap.")
      }
    }
  }

  private func validatePrefill() throws {
    if let specPrefillDraft = inference.specPrefillDraft {
      guard ModelStorage.isLocalDirectoryPath(model),
        ModelStorage.isLocalDirectoryPath(specPrefillDraft),
        draftModel == nil, inference.coreMLPrefillPath == nil, !mtp, !dflash, !turboKV,
        !inference.preemption, !streamExperts, !audio, !vision, inference.exportPrefill == nil,
        !info
      else {
        throw ValidationError(
          "SpecPrefill requires separate local text checkpoints and ordinary decoding.")
      }
    }
    if let memLimit, !(1...OptionLimit.maxMiB).contains(memLimit) {
      throw ValidationError("--mem-limit requires a positive MiB value within the supported range.")
    }
    if let coreMLPrefillPath = inference.coreMLPrefillPath {
      guard !coreMLPrefillPath.isEmpty, ModelStorage.isLocalDirectoryPath(model) else {
        throw ValidationError(
          "--coreml-prefill requires a compiled sidecar and a local model directory.")
      }
      guard parallel == 1, ctxSize == nil, !turboKV, !streamExperts, !vision, !audio,
        !mtp, draftModel == nil, !dflash
      else {
        throw ValidationError(
          "--coreml-prefill requires one text slot and an ordinary unbounded MLX KV cache.")
      }
    }
  }

  private func validateDrafts() throws {
    if let dflashBlockSize {
      guard dflash else {
        throw ValidationError("--dflash-block-size requires --dflash.")
      }
      guard dflashBlockSize > 0 else {
        throw ValidationError("--dflash-block-size must be positive.")
      }
    }
    if dflash, mtp {
      throw ValidationError("Choose either --dflash or --mtp.")
    }
    if mtp, !(1..<Int.max).contains(numMtpTokens) {
      throw ValidationError(
        "Set --num-mtp-tokens to a positive value with room for one bonus token.")
    }
  }

  private func validatePrediction() throws {
    if mtp, draftModel != nil {
      throw ValidationError("Use --mtp-assistant-model instead of --draft-model with --mtp.")
    }
    if !mtp, mtpAssistantModel != nil {
      throw ValidationError("--mtp-assistant-model requires --mtp.")
    }
    if mtp, audio {
      throw ValidationError("Audio generation does not support --mtp.")
    }
    if mtp, inference.preemption || thinkingBudget != nil {
      throw ValidationError("Use --mtp without --preemption or --thinking-budget.")
    }
    if mtp, turboKV {
      guard ctxSize == nil, !vision, mtpAssistantModel == nil else {
        throw ValidationError(
          "Use TurboQuant MTP with an embedded Qwen text head and omit --ctx-size.")
      }
    }
  }

  private func validateSnapshots() throws {
    guard (0...OptionLimit.maxMiB).contains(inference.promptCacheDiskMB) else {
      throw ValidationError("--prompt-cache-disk-mb must be a nonnegative MiB limit.")
    }
    if inference.stateFormat == .bf16 {
      guard !audio, inference.usesDefaultPrefill, draftModel == nil || dflash
      else {
        throw ValidationError(
          "Use BF16 recurrent state without audio, Core ML prefill, SpecPrefill or a separate draft model."
        )
      }
    }
    if inference.recurrentSnapshot == .int8 {
      guard inference.promptCacheDiskMB > 0, !mtp, !turboKV, inference.kvBits == nil, !audio else {
        throw ValidationError(
          "INT8 recurrent snapshots require a positive --prompt-cache-disk-mb without MTP, KV compression or audio."
        )
      }
    }
  }
}
