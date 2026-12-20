//
//  MLXServer+Drafts.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import DFlash
import Foundation
import LMDModels
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

private let log = AppLogger.logger(category: "MLXServerDrafts")

extension MLXServer {
  private static let maskSidecarWidth = 3_072

  struct QwenDraftTarget {
    let hiddenSize: Int
    let vocabularySize: Int
    let hiddenLayers: Int
    let maxPositionEmbeddings: Int
    let numExperts: Int
  }

  private struct DraftSelection {
    let target: any DFlashTargetModel
    let flashNext: Qwen4ExpDFlashTarget?
    let flashNextLimit: Int?
    let releasedFlashNext: Bool
    let qwen35: QwenDraftTarget?
    let family: Qwen35MoEDraft?
    let flint: FlintConfiguration?
    let inkling: Inkling2DFlashTarget?
    let reference: String
    let gguf: Bool
  }

  private struct DraftCheckpoint {
    let directory: URL
    let config: DFlashDraftConfiguration
    let metadata: Data
    let tokenizer: (any MLXLMCommon.Tokenizer)?
  }

  static func qwen35DraftTarget(_ model: any MLXLMCommon.LanguageModel) -> QwenDraftTarget? {
    if let vision = (model as? Qwen35VisionDFlashTarget)?.target ?? (model as? MLXVLM.Qwen35) {
      let text = vision.config.textConfiguration
      return QwenDraftTarget(
        hiddenSize: text.hiddenSize,
        vocabularySize: text.vocabularySize,
        hiddenLayers: text.hiddenLayers,
        maxPositionEmbeddings: text.maxPositionEmbeddings,
        numExperts: text.numExperts)
    }
    guard
      let text = (model as? MLXLLM.Qwen35Model)?.configuration
        ?? (model as? MLXLLM.Qwen35TextModel)?.configuration
    else { return nil }
    return QwenDraftTarget(
      hiddenSize: text.hiddenSize,
      vocabularySize: text.vocabularySize,
      hiddenLayers: text.hiddenLayers,
      maxPositionEmbeddings: text.maxPositionEmbeddings,
      numExperts: text.numExperts)
  }

  private static func moeDraftFamily(_ model: any DFlashTargetModel) throws -> Qwen35MoEDraft? {
    if let vision = model as? Qwen35VisionDFlashTarget {
      // Validate the registered root type as well as the nested text geometry.
      let data = try JSONEncoder().encode(vision.target.config)
      return try Qwen35MoEDraft(target: data)
    }
    if let wrapper = model as? MLXLLM.Qwen35Model {
      guard wrapper.modelType == "qwen3_5_moe" else { return nil }
      return Qwen35MoEDraft(wrapper.configuration)
    }
    guard let text = (model as? MLXLLM.Qwen35TextModel)?.configuration else { return nil }
    return Qwen35MoEDraft(text)
  }

  private func supportsExplicitNativeMoEDraft(_ target: any DFlashTargetModel, gguf: Bool) -> Bool {
    guard draftModel != nil, noVision, !vision, !audio, !gguf,
      let moe = target as? MLXLLM.Qwen35MoEModel, moe.modelType == "qwen3_5_moe"
    else { return false }
    return Qwen35MoEDraft.supportsExplicitNativeTarget(moe.configuration)
  }

  func validateVisionDFlash() throws {
    guard vision, dflash else { return }
    guard parallel == 1, !preemption, !audio, !streamExperts, !mtp,
      coreMLPrefillPath == nil, specPrefillDraft == nil, exportPrefill == nil,
      stateFormat == .fp32, attentionFormat == nil, !turboKV, kvBits == nil,
      recurrentSnapshot == .exact, promptCacheDiskMB == 0, promptCacheEntries == 1,
      (ctxSize ?? 1) > 0
    else {
      throw ValidationError(
        "Use vision DFlash with one native MLX slot, FP32 recurrent state and no prompt snapshots.")
    }
  }

  func loadDFlashDraft(
    target: (any DFlashTargetModel)?,
    tokenizer: (any MLXLMCommon.Tokenizer)? = nil,
    gguf: Bool = false
  ) throws -> (model: DFlashDraftModel, weights: URL) {
    guard let target else {
      throw ValidationError("The target model does not support DFlash.")
    }
    let selection = try selectDraft(target: target, gguf: gguf)
    let checkpoint = try readDraft(reference: selection.reference, tokenizer: tokenizer)
    try validateDraft(selection, checkpoint: checkpoint)
    try validateQwenDraft(selection, config: checkpoint.config)
    return try loadDraftWeights(selection, checkpoint: checkpoint)
  }

  private func selectDraft(target: any DFlashTargetModel, gguf: Bool) throws -> DraftSelection {
    let flashNext = target as? Qwen4ExpDFlashTarget
    let releasedFlashNextLimit = flashNext?.target.dflash2ContextLength
    let explicitFlashNextLimit =
      draftModel != nil && noVision && !gguf
      ? flashNext?.target.explicitNativeDFlash2ContextLength : nil
    let flashNextLimit = releasedFlashNextLimit ?? explicitFlashNextLimit
    if flashNext != nil {
      guard flashNextLimit != nil,
        !vision, !audio, !streamExperts, !preemption, parallel == 1,
        !mtp, adapter == nil, coreMLPrefillPath == nil, specPrefillDraft == nil,
        activeKVDiskMB == nil
      else {
        throw ValidationError(
          "Use a compatible Flash-Next text checkpoint and one native MLX slot for DFlash2.")
      }
    }
    let automatic = releasedFlashNextLimit == nil ? nil : Qwen4ExpConfiguration.dflash2Draft
    let qwen35 = Self.qwen35DraftTarget(target)
    let family = try (qwen35?.numExperts ?? 0) > 0 ? Self.moeDraftFamily(target) : nil
    let selected = draftModel ?? automatic ?? family?.automaticReference(for: model)
    let flint = (target as? FlintModel)?.configuration
    let inkling = target as? Inkling2DFlashTarget
    let reference: String?
    if let inkling, draftModel == nil {
      let profile = try Inkling2DraftProfile(inkling.target.config)
      reference = profile.matchesMini ? Inkling2DraftProfile.draft : nil
    } else {
      reference = DFlashDraftRegistry.resolveDraftRef(
        modelRef: model, draftRef: selected, flint: flint)
    }
    guard let reference,
      !reference.isEmpty
    else {
      throw ValidationError("Specify a local DFlash draft for \(model) with --draft-model.")
    }
    return DraftSelection(
      target: target,
      flashNext: flashNext,
      flashNextLimit: flashNextLimit,
      releasedFlashNext: releasedFlashNextLimit != nil,
      qwen35: qwen35,
      family: family,
      flint: flint,
      inkling: inkling,
      reference: reference,
      gguf: gguf)
  }

  private func readDraft(reference: String, tokenizer: (any MLXLMCommon.Tokenizer)?) throws
    -> DraftCheckpoint
  {
    guard let directory = resolveModelDirectory(modelId: reference) else {
      throw ValidationError("Cannot find config.json for the local DFlash draft \(reference).")
    }
    let config: DFlashDraftConfiguration
    let metadata: Data
    do {
      metadata = try Data(contentsOf: directory.appendingPathComponent("config.json"))
      config = try JSONDecoder().decode(DFlashDraftConfiguration.self, from: metadata)
    } catch {
      throw ValidationError("Cannot read the DFlash configuration for \(reference): \(error)")
    }
    return DraftCheckpoint(
      directory: directory,
      config: config,
      metadata: metadata,
      tokenizer: tokenizer)
  }

  private func validateDraft(_ selected: DraftSelection, checkpoint: DraftCheckpoint) throws {
    let config = checkpoint.config
    let tokenizer = checkpoint.tokenizer
    let metadata = checkpoint.metadata
    let reference = selected.reference
    let qwen35 = selected.qwen35
    let explicitMoE =
      config.isQwen35DFlash2 && selected.family == nil
      && supportsExplicitNativeMoEDraft(selected.target, gguf: selected.gguf)
    if config.usesDeclaredMaskSidecar {
      guard explicitMoE, qwen35?.hiddenSize == Self.maskSidecarWidth else {
        throw ValidationError(
          "A declared mask sidecar requires an explicit native MoE target of width 3072.")
      }
    }
    try validateFlint(selected, checkpoint: checkpoint)
    try validateFlashNext(selected, checkpoint: checkpoint)
    if let inkling = selected.inkling {
      guard let tokenizer else { throw ValidationError("Use the Inkling target tokenizer.") }
      try inkling.validate(config, metadata: metadata, tokenizer: tokenizer, context: ctxSize)
    } else if reference == Inkling2DraftProfile.draft {
      throw ValidationError("Select an Inkling-2 loop target for the Inkling DFlash2 draft.")
    }
    if let wrapper = selected.target as? Qwen35VisionDFlashTarget {
      guard vision, !wrapper.target.config.isHeadless,
        qwen35?.numExperts == 0 || (config.isQwen35DFlash2 && selected.family != nil)
      else {
        throw ValidationError("Vision DFlash requires a compatible Qwen generation target.")
      }
    }
    if config.isQwen35DFlash2 {
      try validateSerialDraft(selected, checkpoint: checkpoint, explicitMoE: explicitMoE)
    }
  }

  private func validateFlint(_ selected: DraftSelection, checkpoint: DraftCheckpoint) throws {
    if let flint = selected.flint {
      try flint.validateModelConfiguration()
      guard let tokenizer = checkpoint.tokenizer,
        try checkpoint.config.acceptsFlint(
          flint,
          tokenizer: tokenizer,
          context: ctxSize ?? flint.maxPositionEmbeddings,
          metadata: checkpoint.metadata)
      else {
        throw ValidationError(
          "Check the Flint DFlash2 layer outputs, mask token, dimensions and context.")
      }
    } else if selected.reference == FlintConfiguration.dflash2Draft {
      throw ValidationError("The Flint DFlash2 draft requires a Flint target.")
    }
  }

  private func validateFlashNext(_ selected: DraftSelection, checkpoint: DraftCheckpoint) throws {
    let tokenizer = checkpoint.tokenizer
    let config = checkpoint.config
    if let flashNext = selected.flashNext {
      guard let limit = selected.flashNextLimit, let tokenizer, (ctxSize ?? limit) <= limit else {
        throw ValidationError("Check the Flash-Next DFlash2 context limit.")
      }
      let context = ctxSize ?? limit
      let compatible: Bool
      if selected.releasedFlashNext {
        compatible = config.acceptsFlashNext(tokenizer: tokenizer, context: context)
      } else {
        let target = flashNext.target
        let width = target.embedTokens(MLXArray([0])).dim(-1)
        compatible =
          config.isQwen35DFlash2
          && config.acceptsTarget(
            width: width,
            vocabulary: target.vocabularySize,
            layers: target.kvHeads.count,
            contextLength: context)
        try validateExplicitNativeDraftMask(
          config, tokenizer: tokenizer, directory: checkpoint.directory)
      }
      guard compatible else {
        throw ValidationError(
          "Check the Flash-Next DFlash2 capture layers, mask, dimensions and context.")
      }
    } else if selected.reference == Qwen4ExpConfiguration.dflash2Draft {
      throw ValidationError("The Flash-Next draft requires a Qwen3.8-Flash-Next text target.")
    }
  }

  private func validateSerialDraft(
    _ selected: DraftSelection, checkpoint: DraftCheckpoint, explicitMoE: Bool
  ) throws {
    let config = checkpoint.config
    let tokenizer = checkpoint.tokenizer
    let family = selected.family
    guard
      selected.flint != nil || selected.inkling != nil || selected.flashNext != nil || family != nil
        || explicitMoE || selected.qwen35?.numExperts == 0
    else {
      throw ValidationError(
        "Noncausal DFlash2 requires a compatible Qwen, Flint or Inkling target.")
    }
    guard stateFormat == .fp32, attentionFormat == nil, !turboKV, kvBits == nil,
      recurrentSnapshot == .exact, promptCacheDiskMB == 0, promptCacheEntries == 1
    else {
      throw ValidationError(
        "Use native KV and FP32 recurrent state without prompt snapshots for serial DFlash2.")
    }
    if selected.flint == nil, selected.flashNext == nil, selected.inkling == nil {
      guard let tokenizer,
        family.map({ config.acceptsMoEDraft($0, tokenizer: tokenizer) })
          ?? config.acceptsTokenizer(tokenizer)
      else {
        throw ValidationError("The target tokenizer does not match the DFlash2 mask token.")
      }
      if explicitMoE {
        try validateExplicitNativeDraftMask(
          config, tokenizer: tokenizer, directory: checkpoint.directory)
      }
    }
  }

  private func validateQwenDraft(_ selected: DraftSelection, config: DFlashDraftConfiguration)
    throws
  {
    let target = selected.target
    if config.isDFlash2, !config.isQwen35DFlash2 {
      guard let qwen = target as? Qwen4MoEModel,
        config.acceptsTarget(
          width: qwen.embedTokens(MLXArray([0])).dim(-1),
          vocabulary: qwen.vocabularySize,
          layers: qwen.loraLayers.count)
      else {
        throw ValidationError("DFlash2 requires a compatible Qwen4 MoE text model.")
      }
    } else if target is Qwen4MoEModel {
      throw ValidationError("Qwen4 MoE requires a DFlash2 draft model.")
    } else if let text = selected.qwen35 {
      let limit = ctxSize ?? text.maxPositionEmbeddings
      guard limit <= text.maxPositionEmbeddings,
        config.acceptsTarget(
          width: text.hiddenSize,
          vocabulary: text.vocabularySize,
          layers: text.hiddenLayers,
          contextLength: limit)
      else {
        if config.isQwen35DFlash2 {
          throw ValidationError(
            "Check the Qwen3.8 DFlash2 projections, target layers, attention settings and context length."
          )
        }
        throw ValidationError(
          "Use a full-attention Qwen3.5 DFlash draft with default rotary scaling. "
            + "Check the draft dimensions, target layer IDs, mask token and context length."
        )
      }
    }
  }

  private func loadDraftWeights(
    _ selected: DraftSelection, checkpoint: DraftCheckpoint
  ) throws -> (model: DFlashDraftModel, weights: URL) {
    let config = checkpoint.config
    let directory = checkpoint.directory
    let files = ["weights.safetensors", "model.safetensors"]
    guard
      let url = files.map({ directory.appendingPathComponent($0) }).first(where: { file in
        FileManager.default.fileExists(atPath: file.path)
      })
    else {
      throw ValidationError(
        "Cannot find weights.safetensors or model.safetensors in \(directory.path).")
    }
    do {
      let weights = try loadArrays(url: url)
      // Full-attention Qwen3.5 drafts attend to every committed token in the request.
      let context =
        config.isDFlash2 ? nil : selected.qwen35.map { ctxSize ?? $0.maxPositionEmbeddings }
      let needsMask =
        config.usesDeclaredMaskSidecar
        || (selected.gguf && config.isQwen35DFlash2 && selected.family == .ornith)
      let mask =
        try needsMask
        ? DFlashDraftModel.MaskEmbedding(
          directory: directory, requireFinite: config.usesDeclaredMaskSidecar)
        : nil
      let draft = DFlashDraftModel(config, fullContextLength: context, maskEmbedding: mask)
      let tensors = draft.sanitize(weights: weights)
      if selected.qwen35 != nil || selected.flint != nil || selected.flashNext != nil
        || selected.inkling != nil
      {
        let expected = Set(draft.parameters().flattened().map(\.0))
        guard expected == Set(tensors.keys) else {
          throw ValidationError(
            "Match the DFlash weight keys to the configured projections and biases.")
        }
        let allowed: Set<MLX.DType> = [.float16, .bfloat16, .float32]
        guard tensors.values.allSatisfy({ allowed.contains($0.dtype) }) else {
          throw ValidationError("Use FP16, BF16 or FP32 weights for the DFlash draft.")
        }
      }
      let parameters = ModuleParameters.unflattened(tensors)
      try draft.update(
        parameters: parameters,
        verify: config.isDFlash2 ? .all : [.allModelKeysSet, .shapeMismatch])
      return (draft, url)
    } catch {
      throw ValidationError("Cannot load DFlash weights from \(url.path): \(error)")
    }
  }

  private func validateExplicitNativeDraftMask(
    _ config: DFlashDraftConfiguration, tokenizer: any MLXLMCommon.Tokenizer, directory: URL
  ) throws {
    let sidecar = directory.appendingPathComponent("mask_embedding.safetensors")
    guard config.acceptsExplicitNativeTokenizer(tokenizer) else {
      throw ValidationError("Use the target's <|mask|> token for an explicit native DFlash2 draft.")
    }
    let exists = FileManager.default.fileExists(atPath: sidecar.path)
    if config.usesDeclaredMaskSidecar {
      guard exists else {
        throw ValidationError(
          "Provide mask_embedding.safetensors for the declared draft mask sidecar.")
      }
    } else if exists {
      throw ValidationError(
        "Set dflash_config.mask_source to sidecar before supplying mask_embedding.safetensors.")
    }
  }
}
