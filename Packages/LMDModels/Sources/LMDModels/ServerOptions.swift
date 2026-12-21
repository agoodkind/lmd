//
//  ServerOptions.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

public protocol ServerOptions {
  var preemption: Bool { get }
  var vision: Bool { get }
  var audio: Bool { get }
  var streamExperts: Bool { get }
  var ssdPrefetch: Bool { get }
  var mtp: Bool { get }
  var dflash: Bool { get }
  var info: Bool { get }
  var turboKV: Bool { get }
  var bf16KV: Bool { get }
  var int8KV: Bool { get }
  var nvfp4KV: Bool { get }
  var hasAttentionFormat: Bool { get }
  var hasTurboPrecision: Bool { get }
  var usesFP32State: Bool { get }
  var usesExactSnapshots: Bool { get }
  var usesInt8Snapshots: Bool { get }
  var usesBF16State: Bool { get }
  var generationPromptLimit: Int? { get }
  var activeKVDiskMB: Int? { get }
  var exportPrefill: Int? { get }
  var kvBits: Int? { get }
  var ctxSize: Int? { get }
  var memLimit: Int? { get }
  var dflashBlockSize: Int? { get }
  var thinkingBudget: Int? { get }
  var parallel: Int { get }
  var numDraftTokens: Int { get }
  var promptCacheDiskMB: Int { get }
  var numMtpTokens: Int { get }
  var model: String { get }
  var draftModel: String? { get }
  var coreMLPrefillPath: String? { get }
  var specPrefillDraft: String? { get }
  var mtpAssistantModel: String? { get }

  func isLocalDirectory(_ path: String) -> Bool
  func invalidOption(_ message: String) -> any Error
}

// MARK: - OptionLimit

private enum OptionLimit {
  static let bytesPerMiB = 1_048_576
  static let maxMiB = Int.max / bytesPerMiB
  static let draftTokens = 1...4
  static let fourBits = 4
  static let eightBits = 8
  static let bitWidths = [fourBits, eightBits]
}

// MARK: - ServerOptions

extension ServerOptions {
  public func validateGenerationOptions() throws {
    try validateActiveStorage()
    try validateStoredAttention()
    try validateCompression()
    try validatePrefill()
    try validateDrafts()
    try validatePrediction()
    try validateSnapshots()
  }

  private func validateActiveStorage() throws {
    if let generationPromptLimit, generationPromptLimit < 1 {
      throw invalidOption("Use a positive --generation-prompt-limit.")
    }
    if let activeKVDiskMB {
      guard (1...OptionLimit.maxMiB).contains(activeKVDiskMB) else {
        throw invalidOption("--active-kv-disk-mb requires a positive MiB quota.")
      }
      guard parallel > 0, !preemption, !vision, !audio, !streamExperts, !ssdPrefetch,
        !mtp, !dflash, draftModel == nil || OptionLimit.draftTokens.contains(numDraftTokens),
        coreMLPrefillPath == nil, exportPrefill == nil, specPrefillDraft == nil, !info
      else {
        throw invalidOption(
          "Use active disk KV storage with ordinary text or one to four draft proposals.")
      }
      guard !hasAttentionFormat, kvBits == nil, !turboKV, usesFP32State,
        usesExactSnapshots, promptCacheDiskMB == 0
      else {
        throw invalidOption(
          "Use active disk KV storage without other cache formats or saved disk prompts.")
      }
      if let ctxSize, ctxSize < 1 {
        throw invalidOption("Use a positive --ctx-size for active disk KV storage.")
      }
    }
  }

  private func validateStoredAttention() throws {
    if bf16KV || int8KV {
      guard bf16KV != int8KV, !nvfp4KV, !turboKV, kvBits == nil else {
        throw invalidOption("Select one attention cache format without additional KV compression.")
      }
      let pairedDraft = promptCacheDiskMB > 0
      let embedded = mtpAssistantModel == nil && usesFP32State
      guard !vision || (!mtp && !dflash && draftModel == nil),
        !audio, !mtp || embedded, !info, exportPrefill == nil, coreMLPrefillPath == nil,
        specPrefillDraft == nil, draftModel == nil || dflash || pairedDraft, !preemption || dflash
      else {
        throw invalidOption(
          "Use stored attention with text, serial Qwen MTP, Qwen4 DFlash2, or paired Qwen2 disk snapshots."
        )
      }
    }
    if nvfp4KV {
      guard kvBits == nil, !turboKV, !mtp, !audio, !vision, specPrefillDraft == nil,
        coreMLPrefillPath == nil, exportPrefill == nil, draftModel == nil || dflash
      else {
        throw invalidOption(
          "Use --nvfp4-kv with Qwen4 MoE text or DFlash2, without other KV compression.")
      }
    }
  }

  private func validateCompression() throws {
    if let kvBits {
      guard OptionLimit.bitWidths.contains(kvBits) else {
        throw invalidOption("Use --kv-bits 4 or 8.")
      }
      guard !turboKV, ctxSize == nil, !preemption, !streamExperts, !audio,
        !dflash, !mtp, !vision || draftModel == nil, specPrefillDraft == nil,
        coreMLPrefillPath == nil, exportPrefill == nil, !info
      else {
        throw invalidOption(
          "Use --kv-bits with ordinary unbounded MLX text generation and without TurboQuant.")
      }
    }
    if hasTurboPrecision {
      guard ctxSize == nil, !preemption, !streamExperts || mtp, !audio, !dflash,
        !vision || draftModel == nil
      else {
        throw invalidOption("Use --turbo-kv-bits with ordinary text generation and no context cap.")
      }
    }
  }

  private func validatePrefill() throws {
    if let specPrefillDraft {
      guard isLocalDirectory(model), isLocalDirectory(specPrefillDraft),
        draftModel == nil, coreMLPrefillPath == nil, !mtp, !dflash, !turboKV,
        !preemption, !streamExperts, !audio, !vision, exportPrefill == nil, !info
      else {
        throw invalidOption(
          "SpecPrefill requires separate local text checkpoints and ordinary decoding.")
      }
    }
    if let memLimit, !(1...OptionLimit.maxMiB).contains(memLimit) {
      throw invalidOption("--mem-limit requires a positive MiB value within the supported range.")
    }
    if let coreMLPrefillPath {
      guard !coreMLPrefillPath.isEmpty, isLocalDirectory(model) else {
        throw invalidOption(
          "--coreml-prefill requires a compiled sidecar and a local model directory.")
      }
      guard parallel == 1, ctxSize == nil, !turboKV, !streamExperts, !vision, !audio,
        !mtp, draftModel == nil, !dflash
      else {
        throw invalidOption(
          "--coreml-prefill requires one text slot and an ordinary unbounded MLX KV cache.")
      }
    }
  }

  private func validateDrafts() throws {
    if let dflashBlockSize {
      guard dflash else {
        throw invalidOption("--dflash-block-size requires --dflash.")
      }
      guard dflashBlockSize > 0 else {
        throw invalidOption("--dflash-block-size must be positive.")
      }
    }
    if dflash, mtp {
      throw invalidOption("Choose either --dflash or --mtp.")
    }
    if mtp, !(1..<Int.max).contains(numMtpTokens) {
      throw invalidOption("Set --num-mtp-tokens to a positive value with room for one bonus token.")
    }
  }

  private func validatePrediction() throws {
    if mtp, draftModel != nil {
      throw invalidOption("Use --mtp-assistant-model instead of --draft-model with --mtp.")
    }
    if !mtp, mtpAssistantModel != nil {
      throw invalidOption("--mtp-assistant-model requires --mtp.")
    }
    if mtp, audio {
      throw invalidOption("Audio generation does not support --mtp.")
    }
    if mtp, preemption || thinkingBudget != nil {
      throw invalidOption("Use --mtp without --preemption or --thinking-budget.")
    }
    if mtp, turboKV {
      guard ctxSize == nil, !vision, mtpAssistantModel == nil else {
        throw invalidOption(
          "Use TurboQuant MTP with an embedded Qwen text head and omit --ctx-size.")
      }
    }
  }

  private func validateSnapshots() throws {
    guard (0...OptionLimit.maxMiB).contains(promptCacheDiskMB) else {
      throw invalidOption("--prompt-cache-disk-mb must be a nonnegative MiB limit.")
    }
    if usesBF16State {
      guard !audio, specPrefillDraft == nil, coreMLPrefillPath == nil,
        exportPrefill == nil, draftModel == nil || dflash
      else {
        throw invalidOption(
          "Use BF16 recurrent state without audio, Core ML prefill, SpecPrefill or a separate draft model."
        )
      }
    }
    if usesInt8Snapshots {
      guard promptCacheDiskMB > 0, !mtp, !turboKV, kvBits == nil, !audio else {
        throw invalidOption(
          "INT8 recurrent snapshots require a positive --prompt-cache-disk-mb without MTP, KV compression or audio."
        )
      }
    }
  }
}
