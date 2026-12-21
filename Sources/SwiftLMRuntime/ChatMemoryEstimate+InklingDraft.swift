//
//  ChatMemoryEstimate+InklingDraft.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLXVLM
import SwiftLMCore

extension ChatMemoryEstimate {
  static func inklingProfile(_ data: Data) throws -> Inkling2DraftProfile {
    do {
      return try JSONDecoder().decode(Inkling2DraftProfile.self, from: data)
    } catch {
      throw EstimationError.invalid("Check the Inkling loop configuration. \(error)")
    }
  }

  struct InklingBudget {
    let profile: Inkling2DraftProfile
    let model: Model
    var text: Inkling2TextConfiguration { profile.configuration.textConfiguration }

    init(_ profile: Inkling2DraftProfile, model: Model) {
      self.profile = profile
      self.model = model
    }

    func costs(tokens: Int64, step: Int64, draft: Model, vision: Bool) throws -> Costs {
      guard let block = draft.blockSize, let features = draft.dflashConfig?.targetLayerIds.count,
        tokens > 0, tokens <= profile.maximum
      else { throw EstimationError.invalid("Check the Inkling draft block width and context.") }
      let bytes = try model.elementBytes()
      let chunk = min(step, tokens)
      let capacity = try sum(Int64(text.slidingWindow), block - 1)
      let pages = try min(capacity, sum(tokens, Limits.cacheStep - 1))
      let ring = try max(pages, min(tokens, sum(capacity, chunk - 1)))
      let global = try cacheRows(tokens, bits: Int(bytes * Limits.bitsPerByte))
      // The target keeps a distinct attention cache and convolution state per loop visit.
      let sliding = Set(text.localLayerIds)
      let local = Int64(text.layerVisits.count { sliding.contains($0) })
      let full = Int64(profile.visits) - local
      let window = max(block, min(chunk, Int64(Inkling2.maximumSpeculativeRewind)))
      let history = try sum(window, product(Limits.pair, Int64(text.convolutionKernelSize - 1)))
      let cache = try sum(
        visitBytes(local, rows: ring, history: history, bytes: bytes, sliding: true),
        visitBytes(full, rows: global, history: history, bytes: bytes, sliding: false))
      let row = try product(Int64(features), model.hiddenSize, bytes)
      let capture = try product(tokens, row)
      let media = try vision ? imageWork(tokens) : 0
      let prompt = try workspace(chunk, tokens: tokens, bytes: bytes)
      let verify = try workspace(block, tokens: tokens, bytes: bytes)
      // DSpark joins the prompt chunks once. DFlash then packs the selected visits.
      return try Costs(
        cache: cache,
        prefill: sum(cache, prompt, capture, media),
        decode: sum(cache, verify, product(block, row, Limits.pair), media),
        capture: capture)
    }

    private func visitBytes(
      _ count: Int64, rows: Int64, history: Int64, bytes: Int64, sliding: Bool
    ) throws -> Int64 {
      let heads = sliding ? text.slidingKVHeads : text.kvHeads
      let size = sliding ? text.slidingHeadDim : text.headDim
      let width = try product(Int64(heads), Int64(size))
      let attention = try product(rows, width, Limits.pair, bytes)
      // Key, value, post-attention and post-MLP convolutions retain their input windows.
      let states = try product(
        history, sum(width, model.hiddenSize), Limits.pair, Limits.floatBytes)
      return try product(count, sum(attention, states))
    }

    private func workspace(_ rows: Int64, tokens: Int64, bytes: Int64) throws -> Int64 {
      let projections: Int64 = 3
      let heads = Int64(max(text.attentionHeads, text.slidingAttentionHeads))
      let width = Int64(max(text.headDim, text.slidingHeadDim))
      let relative = Int64(max(text.relativeExtent, text.slidingWindow))
      let hidden = model.hiddenSize
      let blockCount = Int64(profile.visits / text.layersPerBlock + 1)
      let states = try product(rows, hidden, blockCount, Limits.floatBytes)
      let scores =
        try bytes == Limits.halfBytes && (model.dtype ?? model.torchDtype) == "bfloat16"
        ? product(heads, tokens, Limits.floatBytes)
        : product(rows, heads, tokens, projections, Limits.floatBytes)
      let attention = try product(
        rows, heads, sum(product(width, projections), relative), Limits.floatBytes)
      let expert = try sum(product(projections, Int64(text.intermediateSize)), hidden)
      let routed = try product(rows, Int64(text.expertsPerToken), expert, Limits.floatBytes)
      let logits = try product(rows, model.vocabSize, Limits.floatBytes)
      return try sum(states, max(sum(attention, scores), routed, logits))
    }

    private func imageWork(_ tokens: Int64) throws -> Int64 {
      guard let tower = profile.configuration.visionConfiguration, tower.patchSize > 0,
        tower.mergeSize > 0, tower.attentionHeads > 0, tower.hiddenSize > 0,
        tower.hiddenSize.isMultiple(of: tower.attentionHeads), tower.projectionHiddenSize > 0,
        let inner = Int64(exactly: Double(tower.hiddenSize) * Double(tower.mlpRatio)), inner > 0
      else { throw EstimationError.invalid("Check the Inkling image encoder.") }
      let merge = Int64(tower.mergeSize)
      let patch = Int64(tower.patchSize)
      let patches = try product(tokens, merge, merge)
      let channels: Int64 = 3
      let inputs = try product(patches, patch, patch, channels, Limits.floatBytes, Limits.pair)
      let width = Int64(tower.hiddenSize)
      let heads = Int64(tower.attentionHeads)
      let work = try product(patches, max(product(width, channels), inner), Limits.floatBytes)
      let scores =
        try Limits.FusedHeadWidth(rawValue: width / heads) == nil
        ? product(patches, patches, heads, Limits.pair, Limits.floatBytes) : 0
      let projection = try product(
        tokens, Int64(tower.projectionHiddenSize), Limits.pair, Limits.floatBytes)
      let embeddings = try product(tokens, model.hiddenSize, Limits.pair, Limits.floatBytes)
      return try sum(inputs, embeddings, max(sum(work, scores), projection))
    }
  }
}

// MARK: - ChatMemoryEstimate.Model

extension ChatMemoryEstimate.Model {
  static func readInklingDraftTarget(
    _ data: Data, options: ChatLoadOptions, decoder: JSONDecoder
  ) throws -> Self {
    let profile = try ChatMemoryEstimate.inklingProfile(data)
    let envelope = try decoder.decode(ChatMemoryEstimate.Envelope.self, from: data)
    guard options.supportsVisionDFlash, options.adapter == nil,
      !options.usesVisionDFlash || profile.configuration.visionConfiguration != nil,
      var target = envelope.textConfig, target.modelType == "inkling2_loop_text"
    else {
      throw ChatMemoryEstimate.EstimationError.invalid(
        "Use one native Inkling DFlash2 slot with a compatible text or vision checkpoint.")
    }
    target.inklingConfiguration = profile
    target.maxPositionEmbeddings = profile.maximum
    if target.unknownPrecision { target.dtype = "float32" }
    return target
  }
}
