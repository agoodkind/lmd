//
//  NativeMTPPrompt.swift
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
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "NativeMTPPrompt")

struct NativeMTPPrompt {
  let input: LMInput
  let tokens: [Int]
  let target: any LanguageModel
  let targetCache: [KVCache]
  let drafter: any MTPDrafterModel
  let parameters: GenerateParameters
  let blockSize: Int
  let components: GenerationComponents
  let store: PromptCache
  let scope: PromptCacheScope
  let prefill: PrefillState

  struct Prefix {
    let assistant: [KVCache]
    let hidden: MLXArray
    let length: Int
  }

  struct Layout {
    let targetHeads: [Int]
    let targetWidth: Int
    let assistantHeads: Int
    let assistantWidth: Int
    let hiddenWidth: Int
    let targetFormat: AttentionCacheFormat?

    func accepts(target: [[MLXArray]], state: NativeMTPPromptState, length: Int) -> Bool {
      guard length > 1, target.count == targetHeads.count,
        state.boundaryHidden.shape == [1, 1, hiddenWidth],
        [.float16, .bfloat16, .float32].contains(state.boundaryHidden.dtype),
        NativeMTPPromptState.plainAttention(
          state.assistant, heads: assistantHeads, length: length - 1, width: assistantWidth)
      else { return false }
      return zip(target, targetHeads).allSatisfy { arrays, heads in
        guard let targetFormat else {
          return NativeMTPPromptState.plainAttention(
            arrays, heads: heads, length: length, width: targetWidth)
        }
        guard arrays.first?.shape == [1, heads, length, targetWidth] else { return false }
        do {
          let layer = try StoredAttentionCache.make(
            kvHeads: heads,
            headDim: targetWidth,
            format: targetFormat)
          return layer.accepts(arrays, metadata: layer.metadata(length: length), length: length)
        } catch {
          return false
        }
      }
    }
  }

  static func contextLimit(_ candidate: any LanguageModel) throws -> Int? {
    guard let model = nativeTarget(candidate),
      model.configuration.maxPositionEmbeddings > 0,
      try PromptCache.supportsReply(model.newCache(parameters: nil))
    else { return nil }
    return model.configuration.maxPositionEmbeddings
  }

  private static func nativeTarget(_ model: any LanguageModel) -> Qwen35TextModel? {
    if type(of: model) == Qwen35TextModel.self { return model as? Qwen35TextModel }
    guard type(of: model) == Qwen35Model.self || type(of: model) == Qwen35MoEModel.self else {
      return nil
    }
    return (model as? Qwen35Model)?.languageModel
  }

  func preparePrefix() async throws -> Prefix? {
    guard await store.hasNativeMTP else { return nil }
    // The paired prefix ends before TurboQuant converts the target cache.
    var prefixParameters = parameters
    if prefixParameters.kvCache?.strategy.identifier == .turboQuant {
      prefixParameters.kvCache = nil
    }
    guard NativeMTPPromptState.maximumPrefix <= TurboKVPrecision.compressionStart,
      let model = Self.nativeTarget(target), let assistantModel = drafter as? Qwen35MTPDraftModel,
      assistantModel.configuration.mtpNumHiddenLayers == 1,
      case .compressed(let targetWidth) = model.kvCacheStart,
      input.image == nil, input.video == nil, input.audio == nil,
      input.text.mask == nil, input.text.tokens.ndim == 1, input.text.tokens.size == tokens.count,
      prefixParameters.supportsContinuousBatching, parameters.attentionFormat != .nvfp4,
      parameters.maxKVSize == nil, parameters.prefill.chunking != .unchunked,
      components.logitProcessorFactory == nil, components.parameterValidator == nil,
      PromptCache.supportsReply(targetCache, allowStored: parameters.attentionFormat != nil),
      targetCache.allSatisfy({ layer in
        layer.offset == 0 && (layer as? StoredAttentionCache)?.format == parameters.attentionFormat
      })
    else { return nil }
    let length = min(NativeMTPPromptState.maximumPrefix, parameters.prefill.resolvedStepSize())
    guard length > 1, tokens.count > length else { return nil }

    let layout = Layout(
      targetHeads: model.kvHeads,
      targetWidth: targetWidth,
      assistantHeads: assistantModel.configuration.kvHeads,
      assistantWidth: assistantModel.configuration.headDim
        ?? assistantModel.configuration.hiddenSize / assistantModel.configuration.attentionHeads,
      hiddenWidth: assistantModel.configuration.hiddenSize,
      targetFormat: parameters.attentionFormat)
    let prefix = Array(tokens.prefix(length))
    let key = PromptCacheScope(
      digest: NativeMTPPromptState.scopePrefix + (parameters.attentionFormat?.promptPrefix ?? "")
        + (scope.digest ?? ""),
      generation: scope.generation)
    let restored = await store.restoreNativeMTP(
      tokens: prefix, target: targetCache, layout: layout, scope: key, prefill: prefill)
    guard let restored else {
      return try await newPrefix(
        assistantModel: assistantModel,
        layout: layout,
        prefix: prefix,
        key: key)
    }
    try Task.checkCancellation()
    let layer = KVCacheSimple()
    layer.state = restored.assistant
    return Prefix(assistant: [layer], hidden: restored.boundaryHidden, length: length)
  }

  private func newPrefix(
    assistantModel: Qwen35MTPDraftModel,
    layout: Layout,
    prefix: [Int],
    key: PromptCacheScope
  ) async throws -> Prefix {
    let length = prefix.count
    let prompt = input.text.tokens[0..<length].reshaped(1, length)
    var state = LMOutput.State()
    state[mtpEmitFlagKey] = true
    let output = target.nextTokenLogits(
      LMInput.Text(tokens: prompt), cache: targetCache, state: state)
    try (target as? Qwen35Model)?.expertStreaming?.throwIfFailed()
    guard let hidden = output.state?[mtpLastHiddenStatesKey] else {
      throw ValidationError("The Qwen MTP target did not return prompt hidden states.")
    }
    // The last prefix token stands in for the bonus, which leaves the assistant one token behind.
    try assistantModel.validateCompatibility(with: target)
    let last = length - 1
    var prepared = assistantModel.makeState(parameters: nil)
    assistantModel.prepareDrafterState(
      target: target,
      promptTokens: prompt[0..., ..<last],
      targetHidden: hidden[0..., ..<last, 0...],
      firstBonus: prompt[0..., last...],
      positionDeltas: nil,
      state: &prepared,
      sampler: ArgMaxSampler())
    eval(prepared.cache)
    guard let layer = prepared.cache.first, prepared.cache.count == 1 else {
      throw ValidationError("The Qwen MTP prompt cache requires one prediction layer.")
    }
    let snapshot = NativeMTPPromptState(
      assistant: layer.state, boundaryHidden: hidden[0..., (-1)..., 0...])
    try Task.checkCancellation()
    await store.saveNativeMTP(
      tokens: prefix,
      target: targetCache,
      state: snapshot,
      layout: layout,
      scope: key)

    try Task.checkCancellation()
    return Prefix(assistant: prepared.cache, hidden: snapshot.boundaryHidden, length: length)
  }

  func prepare() async throws -> MTPSpeculativeTokenIterator {
    let started = Date()
    let continuation: MTPDrafterContinuation?
    let suffix: LMInput
    if let prefix = try await preparePrefix() {
      continuation = MTPDrafterContinuation(
        state: MTPDrafterState(cache: prefix.assistant, nextPosition: prefix.length - 1),
        targetBoundaryHidden: prefix.hidden,
        targetProcessedTokenCount: prefix.length)
      suffix = LMInput(text: sliceText(input.text, from: prefix.length))
    } else {
      continuation = nil
      suffix = input
    }
    let preparationTime = Date().timeIntervalSince(started)
    var iterator = try MTPSpeculativeTokenIterator(
      input: suffix,
      mainModel: target,
      drafter: drafter,
      mainCache: targetCache,
      promptContinuation: continuation,
      parameters: parameters,
      blockSize: blockSize,
      components: components)
    iterator.promptPrefillTime += preparationTime
    return iterator
  }
}

// MARK: - MLXServer

extension MLXServer {
  func configureNativeMTPDisk(
    target: ModelContainer,
    modelType: String?,
    config: inout ServerConfig,
    execution: inout PromptCacheDisk.Execution
  ) async throws {
    guard mtp, inference.promptCacheDiskMB > 0 else { return }
    let incompatible = ValidationError(
      "Use a local full-attention Qwen3.5 text checkpoint with one embedded MTP layer, "
        + "native prediction state and exact disk snapshots.")
    guard let drafter = config.mtpDrafter, let modelType,
      ["qwen3_5", "qwen3_5_text", "qwen3_5_moe"].contains(modelType), mtpAssistantModel == nil,
      !dflash, draftModel == nil,
      !inference.preemption, !config.isVision, !audio,
      inference.attentionFormat != .nvfp4, inference.kvBits == nil,
      inference.coreMLPrefillPath == nil, inference.specPrefillDraft == nil,
      execution.adapterDigest == nil, gpuLayers == nil, inference.activeKVDiskMB == nil,
      inference.recurrentSnapshot == .exact, inference.stateFormat == .fp32
    else { throw incompatible }
    let loaded = await target.configuration
    guard case .directory(let directory) = loaded.id, directory.isFileURL,
      directory.pathExtension.lowercased() != "gguf", loaded.tokenizerSource == nil,
      await drafter.perform({ context in
        (context.model as? Qwen35MTPDraftModel)?.configuration.mtpNumHiddenLayers == 1
      }),
      let modelLimit = try await target.perform({ try NativeMTPPrompt.contextLimit($0.model) })
    else { throw incompatible }
    let capacity = config.ctxSize ?? modelLimit
    let prefix = min(config.prefillSize, NativeMTPPromptState.maximumPrefix)
    guard prefix > 1, capacity > prefix + 1, capacity <= modelLimit else {
      throw ValidationError(
        "Set the context to fit the native MTP prefix and reply within the model limit.")
    }
    config.ctxSize = capacity
    config.nativeMTPSnapshots = true
    execution.nativeMTP = config.numMtpTokens
  }
}
