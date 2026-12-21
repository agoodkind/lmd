//
//  StandardDraftPrompt.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import LMDServing
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "StandardDraftPrompt")

struct StandardDraftPromptLayers {
  private let target: [KVCache]
  private let draft: [KVCache]
  private let heads: [Int]
  private let targetWidth: Int
  private let draftWidth: Int
  let attentionFormat: AttentionCacheFormat?

  var all: [KVCache] { target + draft }

  init?(
    target: [KVCache],
    draft: [KVCache],
    targetModel: Qwen2Model,
    draftModel: Qwen2Model,
    attentionFormat: AttentionCacheFormat?
  ) {
    let stored = attentionFormat != nil
    guard StandardDraftPrompt.supports(attentionFormat: attentionFormat),
      PromptCache.supportsReply(target, allowStored: stored)
        || target.allSatisfy({ $0 is QuantizedKVCache && CompressedPromptLayer($0) != nil }),
      PromptCache.supportsReply(draft, allowStored: stored),
      !stored
        || (target + draft).allSatisfy({ ($0 as? StoredAttentionCache)?.format == attentionFormat }),
      target.count == targetModel.kvHeads.count, draft.count == draftModel.kvHeads.count,
      case .compressed(let targetWidth) = targetModel.kvCacheStart,
      case .compressed(let draftWidth) = draftModel.kvCacheStart
    else { return nil }
    self.target = target
    self.draft = draft
    self.heads = targetModel.kvHeads + draftModel.kvHeads
    self.targetWidth = targetWidth
    self.draftWidth = draftWidth
    self.attentionFormat = attentionFormat
  }

  func scope(_ request: PromptCacheScope) -> PromptCacheScope {
    let precision = attentionFormat?.promptPrefix ?? ""
    if let first = target.first as? QuantizedKVCache,
      let layout = AffinePromptLayout(cache: target, bits: first.bits)
    {
      return layout.scope(
        PromptCacheScope(
          digest: "paired-target-v1:\(target.count):\(draft.count):\(request.digest ?? "")",
          generation: request.generation))
    }
    return PromptCacheScope(
      digest:
        "standard-draft-v1:\(precision)\(target.count):\(draft.count):\(request.digest ?? "")",
      generation: request.generation)
  }

  func isAt(_ position: Int) -> Bool {
    target.allSatisfy { $0.offset == position } && draft.allSatisfy { $0.offset == position }
  }

  func accepts(_ states: [[MLXArray]], length: Int) -> Bool {
    guard states.count == heads.count else { return false }
    let layers = all
    let types: [DType] = [.float16, .bfloat16, .float32]
    return states.indices.allSatisfy { index in
      let width = index < target.count ? targetWidth : draftWidth
      let shape = [1, heads[index], length, width]
      let pair = states[index]
      if let affine = layers[index] as? QuantizedKVCache {
        let format = CompressedPromptLayer.affine(affine)
        guard
          format.accepts(
            pair,
            metadata: format.metadata(affine.metaState, length: length),
            length: length)
        else { return false }
        let packedValues = 3
        let featureAxis = 3
        return [0, packedValues].allSatisfy { part in
          pair[part].dim(1) == heads[index]
            && pair[part].dim(featureAxis) * (UInt32.bitWidth / affine.bits) == width
        }
      }
      if let stored = layers[index] as? StoredAttentionCache {
        guard pair.first?.shape == shape else { return false }
        return stored.accepts(pair, metadata: stored.metadata(length: length), length: length)
      }
      let tensorCount = 2
      return pair.count == tensorCount
        && pair.allSatisfy { tensor in
          tensor.shape == shape && types.contains(tensor.dtype)
        }
    }
  }
}

// MARK: - StandardDraftPrompt

struct StandardDraftPrompt {
  let input: LMInput
  let tokens: [Int]
  let target: any LanguageModel
  let targetCache: [KVCache]
  let draft: any LanguageModel
  let parameters: GenerateParameters
  let draftTokens: Int
  let store: PromptCache
  let scope: PromptCacheScope
  let prefill: PrefillState

  // Persist one complete prefill chunk. Keep the final token for speculative verification.
  private static let maximumPrefix = 64

  static func usesNativeDraft(_ settings: GenerateParameters) -> Bool {
    settings.kvBits != nil || settings.kvCache?.strategy.identifier == .turboQuant
  }

  static func draftSettings(_ settings: GenerateParameters) -> GenerateParameters {
    var result = settings
    if usesNativeDraft(settings) {
      result.kvBits = nil
      result.kvCache = nil
    }
    return result
  }

  static func supports(attentionFormat: AttentionCacheFormat?) -> Bool {
    attentionFormat == nil || attentionFormat == .bf16 || attentionFormat == .int8
  }

  func prepare() async throws -> SpeculativeTokenIterator? {
    let started = Date()
    guard await store.hasStandardDraft else { return nil }
    let draftCache = try draft.newCache(parameters: Self.draftSettings(parameters))
    guard let boundary = try await preparePrefix(draftCache: draftCache) else { return nil }
    let suffix = LMInput(text: sliceText(input.text, from: boundary))
    let preparationTime = Date().timeIntervalSince(started)
    var iterator = try SpeculativeTokenIterator(
      input: suffix,
      mainModel: target,
      draftModel: draft,
      mainCache: targetCache,
      draftCache: draftCache,
      parameters: parameters,
      numDraftTokens: draftTokens,
      nativeDraftCache: Self.usesNativeDraft(parameters))
    iterator.promptPrefillTime += preparationTime
    return iterator
  }

  func preparePrefix(draftCache: [KVCache]) async throws -> Int? {
    guard await store.hasStandardDraft,
      input.image == nil, input.audio == nil, input.video == nil,
      input.text.mask == nil, input.text.tokens.ndim == 1, input.text.tokens.size == tokens.count,
      Self.draftSettings(parameters).supportsDraftPrefix,
      Self.supports(attentionFormat: parameters.attentionFormat),
      parameters.maxKVSize == nil, parameters.prefill.chunking != .unchunked,
      type(of: target) == Qwen2Model.self, type(of: draft) == Qwen2Model.self,
      let mainModel = target as? Qwen2Model, let draftModel = draft as? Qwen2Model
    else { return nil }
    let boundary = min(Self.maximumPrefix, parameters.prefill.resolvedStepSize())
    guard tokens.count > boundary else { return nil }
    guard
      let pair = StandardDraftPromptLayers(
        target: targetCache,
        draft: draftCache,
        targetModel: mainModel,
        draftModel: draftModel,
        attentionFormat: parameters.attentionFormat),
      pair.isAt(0)
    else { return nil }
    let prefix = Array(tokens.prefix(boundary))
    let key = pair.scope(scope)
    let restored = await store.restoreStandardDraft(
      tokens: prefix, pair: pair, scope: key, prefill: prefill)
    if !restored {
      let batch = input.text.tokens[.newAxis, 0..<boundary]
      _ = mainModel.model(batch, cache: targetCache)
      eval(targetCache)
      try Task.checkCancellation()
      _ = draftModel.model(batch, cache: draftCache)
      eval(draftCache)
      try Task.checkCancellation()
      await store.saveStandardDraft(tokens: prefix, pair: pair, scope: key)
    }
    try Task.checkCancellation()
    return boundary
  }
}
