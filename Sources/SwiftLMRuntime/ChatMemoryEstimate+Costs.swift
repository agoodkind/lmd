//
//  ChatMemoryEstimate+Costs.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "ChatMemoryCosts")

extension ChatMemoryEstimate {
  public enum EstimationError: Error, Equatable, CustomStringConvertible, Sendable {
    case invalid(String)
    case unsupported(String)

    public var description: String {
      switch self {
      case .invalid(let reason): "Invalid chat memory estimate input. \(reason)"
      case .unsupported(let reason): "Unsupported chat memory estimate. \(reason)"
      }
    }
  }

  enum Limits {
    static let cacheStep: Int64 = 256
    static let fullAttentionInterval: Int64 = 4
    static let defaultPrefill = 512
    static let halfBytes: Int64 = 2
    static let floatBytes: Int64 = 4
    static let bitsPerByte: Int64 = 8
    static let pair: Int64 = 2
    static let defaultGroup: Int64 = 64
    static let smallGroup: Int64 = 32
    static let nvGroup: Int64 = 16
    static let fusedMinimum: Int64 = 64

    enum FusedHeadWidth: Int64 {
      case width64 = 64
      case width72 = 72
      case width80 = 80
      case width96 = 96
      case width128 = 128
    }

    static let fourBits = 4
    static let eightBits = 8
    static let groupSizes = [defaultGroup, smallGroup]
    static let affineBits = [fourBits, eightBits]
  }

  struct Layout {
    let attention: Int64
    let index: Int64
    let fixed: Int64
    var linearWidth: Int64 = 0
    var stateCast: Int64 = 0
    var kvFormat: ChatLoadOptions.KVFormat?
  }

  static func reservationLength(_ requested: Int?, maximum: Int?, preemption: Bool) throws -> Int? {
    guard preemption else { return requested }
    guard let tokens = requested ?? maximum, tokens > 0 else {
      throw EstimationError.invalid(
        "Set a context length to reserve the suspended request's cache.")
    }
    return tokens
  }

  static func cacheRows(_ tokens: Int64, bits: Int) throws -> Int64 {
    guard tokens > 0 else { return 0 }
    let upper = try sum(tokens, Limits.cacheStep - 1)
    // Affine growth starts at the previous logical offset, which can fall inside a page.
    if Limits.affineBits.contains(bits) { return upper }
    return try product(upper / Limits.cacheStep, Limits.cacheStep)
  }

  static func incompleteDraft(_ draft: Model?, options: ChatLoadOptions?, bytes: Int64) -> Bool {
    let requested = options?.speculation != nil || options?.draftModel != nil || bytes > 0
    return (requested && (draft == nil || bytes == 0)) || draft?.unknownPrecision == true
  }

  static func scoringCosts(target: Model, draft: Model?, tokens: Int64, step: Int64) throws
    -> Costs
  {
    guard let draft else { throw EstimationError.invalid("Select a SpecPrefill scoring model.") }
    let supported = ["llama", "qwen2", "qwen3"]
    guard supported.contains(target.modelType), supported.contains(draft.modelType),
      target.vocabSize == draft.vocabSize,
      let maximum = target.maxPositionEmbeddings, tokens > 0, tokens <= maximum,
      let draftMaximum = draft.maxPositionEmbeddings,
      draftMaximum > SpecPrefillScorer.defaultLookahead
    else {
      throw EstimationError.invalid(
        "Check SpecPrefill model types, vocabulary sizes and context lengths.")
    }
    let lookahead = Int64(SpecPrefillScorer.defaultLookahead)
    let count = min(tokens - 1, Int64(draftMaximum) - lookahead)
    guard try SpecPrefillPlan(promptCount: Int(count)) != nil else {
      throw EstimationError.invalid("Choose longer contexts for SpecPrefill and draft scoring.")
    }
    let layers = try draft.draftCosts(
      tokens: sum(count, lookahead), step: step, bounded: false, dflash: false)
    let scoring = try SpecPrefillScorer.maximumWorkspaceBytes(
      tokenCount: Int(count), queryHeads: Int(draft.numAttentionHeads))
    // The scorer reads every layer's final query after the draft computes the logits.
    let queries = try product(
      draft.numHiddenLayers, draft.numAttentionHeads, draft.dimension, draft.elementBytes())
    let workspace = max(layers.prefill, try sum(layers.decode, scoring, queries))
    log.debug("memory.scoring_estimated bytes=\(workspace, privacy: .public)")
    return Costs(cache: layers.cache, prefill: workspace, decode: 0)
  }

  struct Reservation {
    let target: Int64
    let draft: Int64
    let prefill: Int64
    let decode: Int64

    var total: Int64 { get throws { try sum(target, draft, max(prefill, decode)) } }
  }

  struct Costs {
    let cache: Int64
    let prefill: Int64
    let decode: Int64
    var capture: Int64 = 0
    var snapshots: SnapshotCosts?

    func includingHistory(_ model: Model, tokens: Int64, bits: Int, diskStep: Int64?) throws
      -> Costs
    {
      if let diskStep {
        let bytes = Int64(bits) / Limits.bitsPerByte
        return try activeCosts(model, tokens: tokens, step: diskStep, bytes: bytes, base: self)
      }
      guard ["llama", "qwen2", "qwen3"].contains(model.modelType) else { return self }
      if let snapshots {
        return try Costs(
          cache: cache,
          prefill: sum(prefill, cache),
          decode: sum(decode, cache),
          snapshots: snapshots)
      }
      if Limits.affineBits.contains(bits), tokens > 1 {
        // The allocated row count includes growth padding. Each saved row uses the
        // same packed keys, values, scales and biases as the active affine cache.
        let rows = try cacheRows(tokens, bits: bits)
        let stored = try SnapshotCosts(tokens: tokens, row: cache / rows, recurrent: 0)
        return try Costs(
          cache: cache,
          prefill: sum(prefill, cache),
          decode: sum(decode, cache),
          capture: capture,
          snapshots: stored)
      }
      guard tokens >= Limits.cacheStep else { return self }
      let count = try product(model.numHiddenLayers, Limits.pair)
      let tensor = cache / count
      let padding = try allocatorPadding([tensor], pageSize: Int64(getpagesize()))
      let allocated = try sum(tensor, padding)
      let history = try product(count, allocated)
      // During growth, Metal reads the previous history while writing its replacement.
      // The current layer can also need a separate K/V pair for a slice update.
      let overlap = try sum(history - cache, history, product(Limits.pair, allocated))
      let pair = try model.keyValuePair(bytes: Int64(bits) / Limits.bitsPerByte, bits: bits)
      let row = try product(model.numHiddenLayers, pair)
      let retained = try SnapshotCosts(tokens: tokens, row: row, recurrent: 0)
      return try Costs(
        cache: cache,
        prefill: sum(prefill, overlap),
        decode: sum(decode, overlap),
        capture: capture,
        snapshots: retained)
    }

    private func workspace(slots: Int64, draft: Costs?, suspended: Int64) throws -> (
      prefill: Int64, decode: Int64
    ) {
      // The draft projects target features before trimming its context window.
      let packed = slots > 1 ? capture : 0
      let projecting = try sum(packed, draft?.prefill ?? 0)
      let preparing = try product(slots, sum(capture, max(prefill, projecting)))
      let generating = try product(slots, max(decode, draft?.decode ?? 0))
      let retained = try product(suspended, capture)
      return (try sum(preparing, retained), try sum(generating, retained))
    }

    func reservation(slots: Int64, suspended: Int64, draft: Costs?) throws -> Reservation {
      let resident = try sum(slots, suspended)
      let targetCache = try product(resident, cache)
      let draftCache = try product(resident, draft?.cache ?? 0)
      let workspace = try workspace(slots: slots, draft: draft, suspended: suspended)
      return Reservation(
        target: targetCache, draft: draftCache, prefill: workspace.prefill, decode: workspace.decode
      )
    }

    func retainedBytes(entries: Int) throws -> SnapshotCosts? {
      guard let snapshots else { return nil }
      guard entries > 0 else { throw EstimationError.invalid("Use a positive prompt cache size.") }
      let scaled = try snapshots.scaled(by: Int64(entries))
      let total = try scaled.total
      log.debug(
        "memory.prompt_snapshots_estimated entries=\(entries, privacy: .public) bytes=\(total, privacy: .public)"
      )
      return scaled
    }
  }

  struct SnapshotCosts {
    let prompt: Int64
    let history: Int64
    var total: Int64 { get throws { try sum(prompt, history) } }

    private init(prompt: Int64, history: Int64) {
      self.prompt = prompt
      self.history = history
    }

    init(tokens: Int64, row: Int64, recurrent: Int64) throws {
      guard tokens > 1 else {
        self.init(prompt: 0, history: 0)
        return
      }
      // SwiftLM keeps up to four earlier recurrent states and one complete reply page.
      let checkpoints: Int64 = 4
      let page: Int64 = 32
      let promptBytes = try sum(recurrent, product(tokens - 1, row))
      let lastPromptPosition = tokens - 1
      let earlier = try product(min(checkpoints, lastPromptPosition - 1), recurrent)
      let end = tokens - tokens % page
      let reply = try end > 0 ? sum(recurrent, recurrent, product(end, row)) : 0
      // The reply shares all prompt rows. Reserve only the additional bytes.
      let extra = max(0, reply - promptBytes)
      self.init(prompt: promptBytes, history: try sum(earlier, extra))
    }

    func scaled(by entries: Int64) throws -> Self {
      try Self(prompt: product(entries, prompt), history: product(entries, history))
    }
  }

  static func product(_ factors: Int64...) throws -> Int64 {
    try factors.reduce(1) { partial, factor in
      let (value, overflow) = partial.multipliedReportingOverflow(by: factor)
      guard !overflow else { throw EstimationError.invalid("Tensor size exceeds Int64.") }
      return value
    }
  }

  static func sum(_ parts: Int64...) throws -> Int64 {
    try parts.reduce(0) { partial, part in
      let (value, overflow) = partial.addingReportingOverflow(part)
      guard !overflow else { throw EstimationError.invalid("Memory total exceeds Int64.") }
      return value
    }
  }
}
