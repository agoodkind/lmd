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
    static let checkpoints: Int64 = 4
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

  struct Target {
    let model: Model
    private let mimo: MiMoV2?
    private let visionMetadata: Data?
    private let gguf: GGUFWorkspace?
    private let options: ChatLoadOptions?
    private let bounded: Bool

    init(
      metadata: Data,
      options: ChatLoadOptions?,
      context: Int?,
      kvBits: Int?,
      gguf: GGUFWorkspace?,
      vision: Bool,
      float32Weights: Bool = false
    ) throws {
      self.gguf = gguf
      self.options = options
      bounded = context != nil
      visionMetadata = vision || (options?.usesVisionDFlash == true && gguf == nil) ? metadata : nil
      if isMiMoV2(metadata) {
        guard gguf == nil, !vision else {
          throw EstimationError.invalid("Use a converted MiMo V2 text checkpoint.")
        }
        var text = try MiMoV2(metadata)
        try text.accountForStorage(float32: float32Weights)
        try text.validate(options, context: context, kvBits: kvBits)
        model = text.model
        mimo = text
      } else {
        model = try Model.read(metadata, options: options)
        mimo = nil
      }
    }

    func costs(tokens: Int64, step: Int64, bits: Int, draft: Model?, promptCaching: Bool) throws
      -> Costs
    {
      if let mimo {
        return try mimo.costs(
          tokens: tokens,
          step: step,
          bits: bits,
          bounded: bounded,
          promptCaching: promptCaching && draft == nil)
      }
      let dflash = options?.usesDFlash == true
      if model.modelType == "flint", let draft {
        return try model.flintCosts(tokens: tokens, step: step, draft: draft, bits: bits)
      }
      if let inkling = model.inklingConfiguration, let draft {
        return try InklingBudget(inkling, model: model).costs(
          tokens: tokens, step: step, draft: draft, vision: options?.usesVisionDFlash == true)
      }
      let sparse = options?.prefillBackend == .specPrefill
      let tower = try visionMetadata.map { try qwenImageWorkspace(metadata: $0, tokens: tokens) }
      let image = tower ?? gguf?.image
      let media = options?.usesVisionDFlash == true
      var costs = try model.costs(
        tokens: tokens,
        step: step,
        bits: bits,
        bounded: bounded && !dflash && !sparse,
        dflash: dflash ? draft : nil,
        gguf: gguf,
        options: options,
        promptCaching: promptCaching && (draft == nil || sparse || dflash),
        image: media ? nil : image)
      if media {
        guard let image else { throw EstimationError.invalid("Provide a DFlash vision tower.") }
        costs.dflashVision = DFlashVision(image: image, tokens: tokens, step: step)
      }
      try costs.reserveRecurrentBatch(model, tokens: tokens, vision: image != nil, options: options)
      let diskStep = options?.activeKVDiskMB == nil ? nil : step
      return try costs.includingHistory(model, tokens: tokens, bits: bits, diskStep: diskStep)
    }
  }

  struct Layout {
    let attention: Int64
    let index: Int64
    let fixed: Int64
    var linearWidth: Int64 = 0
    var stateCast: Int64 = 0
    var kvFormat: ChatLoadOptions.KVFormat?
    private(set) var verification = false

    mutating func configure(_ options: ChatLoadOptions?) {
      kvFormat = options?.kvFormat
      verification = options?.speculation == .dflash2
    }

    func cacheBytes(
      _ model: Model, pair: Int64, rows: Int64, tokens: Int64, step: Int64, vision: Bool = false
    ) throws -> Int64 {
      var capacity = rows
      var extra: Int64 = 0
      if model.isFlashNext {
        capacity = try max(rows, indexerRows(tokens: tokens, step: step, ratio: 1, aligned: rows))
        extra = try flashNextIndexBytes(
          model, tokens: tokens, step: step, rows: capacity, vision: vision)
      }
      let layer = try sum(product(capacity, sum(pair, index)), extra)
      return try sum(fixed, product(attention, layer))
    }

    private func flashNextIndexBytes(
      _ model: Model, tokens: Int64, step: Int64, rows: Int64, vision: Bool
    ) throws -> Int64 {
      let bytes = try model.elementBytes()
      if vision {
        // The image indexer saves the sine and cosine at every token position.
        guard let factor = model.ropeParameters?.partialRotaryFactor,
          let width = Int64(exactly: (Float(model.dimension) * factor).rounded(.towardZero)),
          width > 0, width.isMultiple(of: Limits.pair), width <= model.dimension,
          let indexerHeadDim = model.indexerHeadDim, width <= indexerHeadDim
        else { throw EstimationError.invalid("Check the Flash-Next rotary dimensions.") }
        return try product(rows, Limits.pair, width, bytes)
      }
      // Text pools complete blocks into an independent buffer after exceeding the budget.
      guard let budget = model.indexerBudget, let ratio = model.indexerCompressRatio, ratio > 0
      else { throw EstimationError.invalid("Check the Flash-Next indexer dimensions.") }
      guard tokens > budget else { return 0 }
      let aligned = try cacheRows(tokens / ratio, bits: Int(bytes * Limits.bitsPerByte))
      // A rejected block can leave the next pooled append inside a 256-row page.
      if verification, tokens / ratio > Limits.cacheStep {
        return try product(sum(tokens / ratio, Limits.cacheStep - 1), index)
      }
      let pooled = try indexerRows(tokens: tokens, step: step, ratio: ratio, aligned: aligned)
      return try product(pooled, index)
    }
  }

  static func reservationLength(_ requested: Int?, maximum: Int?, preemption: Bool) throws -> Int? {
    guard preemption else { return requested }
    guard let tokens = requested ?? maximum, tokens > 0 else {
      throw EstimationError.invalid(
        "Set a context length to reserve the suspended request's cache.")
    }
    return tokens
  }

  static func targetRows(
    tokens: Int64, bits: Int, rotating: Bool, step: Int64, dflashBlock: Int64?
  ) throws -> Int64 {
    if rotating { return tokens }
    guard let dflashBlock, tokens > Limits.cacheStep else {
      return try cacheRows(tokens, bits: bits)
    }
    // Partial acceptance and uneven prompt chunks can start an append inside a page.
    // KVCacheSimple grows only when capacity falls short of the new length. It can
    // retain the previous padding and add the entire append rounded up to whole pages.
    let uneven = step < tokens && !step.isMultiple(of: Limits.cacheStep)
    let append = min(tokens, max(dflashBlock, uneven ? step : 0))
    let growth = try cacheRows(append, bits: bits)
    return try sum(tokens, growth - 1)
  }

  static func cacheRows(_ tokens: Int64, bits: Int) throws -> Int64 {
    guard tokens > 0 else { return 0 }
    let upper = try sum(tokens, Limits.cacheStep - 1)
    // Affine growth starts at the previous logical offset, which can fall inside a page.
    if Limits.affineBits.contains(bits) { return upper }
    return try product(upper / Limits.cacheStep, Limits.cacheStep)
  }

  private static func indexerRows(tokens: Int64, step: Int64, ratio: Int64, aligned: Int64) throws
    -> Int64
  {
    let rows = tokens / ratio
    let page = try product(Limits.cacheStep, ratio)
    if rows > Limits.cacheStep, step < tokens, !page.isMultiple(of: step),
      !step.isMultiple(of: page)
    {
      // An uneven append can add a full page at an offset inside the previous page.
      return try sum(rows, Limits.cacheStep - 1)
    }
    return aligned
  }

  static func incompleteDraft(_ draft: Model?, options: ChatLoadOptions?, bytes: Int64) -> Bool {
    let requested = options?.speculation != nil || options?.draftModel != nil || bytes > 0
    return (requested && (draft == nil || bytes == 0)) || draft?.unknownPrecision == true
  }

  static func scoringCosts(target: Model, draft: Model?, tokens: Int64, step: Int64) throws
    -> Costs
  {
    guard let draft else { throw EstimationError.invalid("Select a SpecPrefill scoring model.") }
    let bytes = try draft.elementBytes()
    let layersWithKeys = try draft.cacheLayout(bytes: bytes).attention
    let attention = layersWithKeys - draft.slidingLayers
    guard !target.slidingAttention, attention > 0,
      try target.cacheLayout(bytes: target.elementBytes()).attention > 0,
      target.vocabSize == draft.vocabSize,
      let maximum = target.maxPositionEmbeddings, tokens > 0, tokens <= maximum,
      maximum <= Int32.max, let draftMaximum = draft.maxPositionEmbeddings,
      draftMaximum > SpecPrefillScorer.defaultLookahead, draftMaximum <= Int32.max
    else {
      throw EstimationError.invalid(
        "Check SpecPrefill model types, vocabulary sizes and context lengths.")
    }
    let lookahead = Int64(SpecPrefillScorer.defaultLookahead)
    let count = min(tokens - 1, Int64(draftMaximum) - lookahead)
    guard try SpecPrefillPlan(promptCount: Int(count)) != nil else {
      throw EstimationError.invalid("Choose longer contexts for SpecPrefill and draft scoring.")
    }
    let positions = try sum(count, lookahead)
    let maximumDraftStep: Int64 = 2_048
    let draftStep = min(step, maximumDraftStep)
    let layers = try draft.draftCosts(
      tokens: positions, step: draftStep, bounded: false, dflash: false)
    let scoring = try SpecPrefillScorer.maximumWorkspaceBytes(
      tokenCount: Int(count), queryHeads: Int(draft.numAttentionHeads))
    // Only full attention layers retain a query for the scorer.
    let queries = try product(attention, draft.numAttentionHeads, draft.dimension, bytes)
    let workspace = try max(
      layers.prefill,
      sum(layers.decode, scoring, queries),
      unfusedAttention(target, tokens: tokens, step: step),
      unfusedAttention(draft, tokens: count, step: draftStep))
    log.debug("memory.scoring_estimated bytes=\(workspace, privacy: .public)")
    var cache = layers.cache
    // KVCacheSimple appends pages at the previous offset when a chunk exceeds capacity.
    if !draftStep.isMultiple(of: Limits.cacheStep), !Limits.cacheStep.isMultiple(of: draftStep) {
      let bits = Int(bytes * Limits.bitsPerByte)
      let rounded = try cacheRows(positions, bits: bits)
      let padding = try sum(positions, Limits.cacheStep - 1) - rounded
      let pair = try draft.keyValuePair(bytes: bytes, bits: bits)
      cache = try sum(cache, product(padding, attention, pair))
    }
    return Costs(cache: cache, prefill: workspace, decode: 0)
  }

  static func unfusedAttention(
    _ model: Model, tokens: Int64, step: Int64, layers: Int64 = 1
  ) throws -> Int64 {
    guard Limits.FusedHeadWidth(rawValue: model.dimension) == nil else { return 0 }
    // Short final chunks can use unfused attention even when Metal fuses a full step.
    let rows = min(step, tokens)
    let bytes = try model.elementBytes()
    let scores = try product(model.numAttentionHeads, bytes)
    let mask = Int64(MemoryLayout<Bool>.stride)
    // Metal can retain each layer's scores, masked scores and probabilities until completion.
    let buffers: Int64 = 3
    let matrices = try product(rows, tokens, layers, sum(product(scores, buffers), mask))
    let inputs = try product(rows, model.hiddenSize, bytes)
    let projections = try product(
      rows, model.dimension, sum(model.numAttentionHeads, model.heads), Limits.pair, bytes)
    return try sum(inputs, projections, matrices)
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
    var prefill: Int64
    var decode: Int64
    var capture: Int64 = 0
    var dflashVision: DFlashVision?
    var snapshots: SnapshotCosts?
    var textPrefill: Int64 = 0
    var pausedCheckpoints: Int64 = 0
    var pausedInputs: Int64 = 0

    mutating func stageCheckpoints(
      tokens: Int64, step: Int64, layout: Layout, options: ChatLoadOptions?
    ) throws {
      guard let snapshots, options?.turboKV != true else { return }
      // Indexed attention reserves the last context position for a reply token.
      let maxPrompt = layout.index > 0 ? tokens - 1 : tokens
      let canPause = options?.preemption == true && maxPrompt > step
      let staged = try snapshots.prefill(prefill, tokens, layout, canPause)
      if options?.usesDFlash == true {
        textPrefill = staged
      } else {
        prefill = staged
      }
      if canPause { pausedCheckpoints = snapshots.checkpointBytes }
    }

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
      // DFlash serves ordinary text completions without allocating a draft cache.
      // Compare both routes after accounting for the draft bytes in the reservation.
      let draftCache = draft?.cache ?? 0
      let chat =
        try dflashVision?.prefill(text: prefill, capture: capture, projecting: projecting)
        ?? sum(capture, max(prefill, projecting))
      let preparing = try product(slots, max(chat, textPrefill - draftCache))
      let generating = try sum(
        product(slots, max(decode, draft?.decode ?? 0)), dflashVision?.retained ?? 0)
      // A committed verification block replaces the prompt features within the same context.
      let pausedChat = try sum(capture, draft?.pausedInputs ?? 0)
      let retained = try product(suspended, max(pausedChat, pausedCheckpoints - draftCache))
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

    mutating func reserveRecurrentBatch(
      _ model: Model, tokens: Int64, vision: Bool, options: ChatLoadOptions?
    ) throws {
      guard model.isQwen35, tokens > 0, !vision, let options, (options.parallel ?? 1) > 1,
        options.speculation == nil, options.draftModel == nil,
        !options.streamExperts, !options.turboKV, options.kvBits == nil, options.kvFormat == nil,
        options.activeKVDiskMB == nil, (options.stateFormat ?? .fp32) == .fp32,
        (options.prefillBackend ?? .mlx) == .mlx
      else { return }
      let recurrent = try model.recurrentLayers()
      guard recurrent > 0, recurrent < model.numHiddenLayers else { return }
      // BatchLayer pads each attention row before concatenation. RecurrentBatchLayer
      // keeps the packed input and updated output state until it saves the rows.
      let packing = try product(Limits.pair, cache)
      prefill = try sum(prefill, packing)
      decode = try sum(decode, packing)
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
    let checkpointBytes: Int64
    var total: Int64 { get throws { try sum(prompt, history) } }

    // A cold prompt can save an anchor at the second turn and a checkpoint every 2,048
    // tokens after that. Inherited states already count against the prompt cache.
    func prefill(
      _ workspace: Int64, _ tokens: Int64, _ layout: Layout, _ canPause: Bool
    ) throws -> Int64 {
      // A second request can evict inherited checkpoints when the model becomes available.
      if canPause { return try sum(workspace, checkpointBytes) }
      let first: Int64 = 3
      let interval: Int64 = 2_048
      guard tokens >= first else { return workspace }
      let count = min(Limits.checkpoints, 1 + (tokens - first) / interval)
      return try sum(workspace, product(count, layout.fixed))
    }

    init(prompt: Int64, history: Int64, checkpointBytes: Int64 = 0) {
      self.prompt = prompt
      self.history = history
      self.checkpointBytes = checkpointBytes
    }

    init(tokens: Int64, row: Int64, recurrent: Int64) throws {
      guard tokens > 1 else {
        self.init(prompt: 0, history: 0)
        return
      }
      // SwiftLM keeps up to four earlier recurrent states and one complete reply page.
      let page: Int64 = 32
      let promptBytes = try sum(recurrent, product(tokens - 1, row))
      let lastPromptPosition = tokens - 1
      let earlier = try product(min(Limits.checkpoints, lastPromptPosition - 1), recurrent)
      let end = tokens - tokens % page
      let reply = try end > 0 ? sum(recurrent, recurrent, product(end, row)) : 0
      // The reply shares all prompt rows. Reserve only the additional bytes.
      let extra = max(0, reply - promptBytes)
      self.init(prompt: promptBytes, history: try sum(earlier, extra), checkpointBytes: earlier)
    }

    func scaled(by entries: Int64) throws -> Self {
      try Self(
        prompt: product(entries, prompt),
        history: product(entries, history),
        checkpointBytes: product(entries, checkpointBytes))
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
