//
//  ChatMemoryEstimate.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "ChatMemoryEstimate")

/// Estimate inference tensor sizes. All slots share weights. Each slot owns its cache.
/// GGUF estimates include a single image within the context window when a projector exists.
/// Actual image sizes, overlapping Metal operations and retained prompts affect the peak.
public struct ChatMemoryEstimate: Codable, Equatable, Sendable {
  public let modelBytes: Int64
  public let allocatorPaddingBytes: Int64?
  /// Each slot can allocate these temporary GGUF buffers during a forward pass.
  public let outputCastBytes: Int64?
  public let layerCastBytes: Int64?
  public let draftBytes: Int64
  public let cacheBytes: Int64
  public let draftCacheBytes: Int64
  public let promptSnapshotBytes: Int64?
  public let historySnapshotBytes: Int64?
  public internal(set) var prefillBytes: Int64
  public internal(set) var decodeBytes: Int64
  public internal(set) var totalBytes: Int64
  public let parallel: Int
  public let contextLength: Int?
  public let kvBits: Int
  public let isLowerBound: Bool
  public internal(set) var expertStreaming: ExpertStorage?
  public internal(set) var adapterBytes: Int64?
  public internal(set) var clusterOverheadBytes: Int64?

  private enum CodingKeys: String, CodingKey {
    case adapterBytes = "adapter_bytes"
    case allocatorPaddingBytes = "allocator_padding_bytes"
    case cacheBytes = "cache_bytes"
    case clusterOverheadBytes = "cluster_overhead_bytes"
    case contextLength = "context_length"
    case decodeBytes = "decode_bytes"
    case draftBytes = "draft_bytes"
    case draftCacheBytes = "draft_cache_bytes"
    case expertStreaming = "expert_streaming"
    case isLowerBound = "is_lower_bound"
    case kvBits = "kv_bits"
    case layerCastBytes = "layer_cast_bytes"
    case modelBytes = "model_bytes"
    case outputCastBytes = "output_cast_bytes"
    case parallel
    case prefillBytes = "prefill_bytes"
    case promptSnapshotBytes = "prompt_snapshot_bytes"
    case historySnapshotBytes = "history_snapshot_bytes"
    case totalBytes = "total_bytes"
  }

  /// Supply activeTokens for a request with unbounded history. Without a token count,
  /// report only the known weights and fixed recurrent state.
  public static func estimate(
    metadata: Data,
    modelBytes: Int64,
    contextLength: Int?,
    options: ChatLoadOptions? = nil,
    draftBytes: Int64 = 0,
    draftMetadata: Data? = nil,
    kvBits: Int? = nil,
    activeTokens: Int? = nil,
    allocatorPaddingBytes: Int64? = nil
  ) throws -> ChatMemoryEstimate {
    try estimate(
      metadata: metadata,
      modelBytes: modelBytes,
      contextLength: contextLength,
      gguf: nil,
      options: options,
      draftBytes: draftBytes,
      draftMetadata: draftMetadata,
      kvBits: kvBits,
      activeTokens: activeTokens,
      allocatorPaddingBytes: allocatorPaddingBytes)
  }

  static func estimateOrdinary(
    metadata: Data,
    modelBytes: Int64,
    contextLength: Int?,
    gguf: GGUFWorkspace?,
    options: ChatLoadOptions? = nil,
    draftBytes: Int64 = 0,
    draftMetadata: Data? = nil,
    kvBits: Int? = nil,
    activeTokens: Int? = nil,
    allocatorPaddingBytes: Int64? = nil,
    promptCaching: Bool = true,
    vision: Bool = false
  ) throws -> ChatMemoryEstimate {
    let slots = Int64(options?.parallel ?? 1)
    let step = options?.prefillSize ?? Limits.defaultPrefill
    guard modelBytes >= 0, draftBytes >= 0, (allocatorPaddingBytes ?? 0) >= 0,
      slots > 0, step > 0, (contextLength ?? 1) > 0, (activeTokens ?? 1) > 0
    else {
      throw EstimationError.invalid("Use nonnegative sizes and positive token and slot counts.")
    }
    let target = try Model.read(metadata, options: options)
    let dflash = options?.usesDFlash == true
    let sparse = options?.prefillBackend == .specPrefill
    let bits = try target.cacheBits(
      options, request: kvBits, bounded: contextLength != nil, gguf: gguf)
    let length = try reservationLength(
      contextLength ?? activeTokens ?? target.loadWindow(options),
      maximum: target.maxPositionEmbeddings,
      preemption: options?.preemption == true)
    // Budget the first image without imposing a context limit on an unbounded model.
    let tokens = length.map(Int64.init) ?? (vision ? ImageWorkspace.defaultTokens : 0)
    let selection = DraftSelection(options: options, metadata: draftMetadata, bytes: draftBytes)
    let (draft, extra) = try selection.prepare(
      target: target, tokens: tokens, step: Int64(step), bounded: contextLength != nil)
    let targetCosts = try target.costs(
      tokens: tokens,
      step: Int64(step),
      bits: bits,
      bounded: contextLength != nil && !dflash && !sparse,
      dflash: dflash ? draft : nil,
      gguf: gguf,
      options: options,
      promptCaching: promptCaching && (draft == nil || sparse || dflash),
      image: vision ? qwenImageWorkspace(metadata: metadata, tokens: tokens) : gguf?.image)
    let diskStep = options?.activeKVDiskMB == nil ? nil : Int64(step)
    let costs = try targetCosts.includingHistory(
      target, tokens: tokens, bits: bits, diskStep: diskStep)
    let uncertainDraft = incompleteDraft(draft, options: options, bytes: draftBytes)
    let reservation = try costs.reservation(
      slots: slots, suspended: Int64(options?.suspendedSlots ?? 0), draft: extra)
    // Text completions can save prompt state even when chat uses a draft.
    let snapshots = try costs.retainedBytes(entries: options?.promptCacheEntries ?? 1)
    let padding =
      try allocatorPaddingBytes
      ?? llamaPadding(target: target, bytes: modelBytes, draft: draft, draftBytes: draftBytes)
    let total = try sum(
      modelBytes, padding ?? 0, draftBytes, reservation.total, snapshots?.total ?? 0)
    log.debug("memory.estimated slots=\(slots, privacy: .public) bytes=\(total, privacy: .public)")
    return ChatMemoryEstimate(
      modelBytes: modelBytes,
      allocatorPaddingBytes: padding,
      outputCastBytes: gguf?.outputCasts,
      layerCastBytes: gguf?.layerCasts,
      draftBytes: draftBytes,
      cacheBytes: reservation.target,
      draftCacheBytes: reservation.draft,
      promptSnapshotBytes: snapshots?.prompt,
      historySnapshotBytes: snapshots?.history,
      prefillBytes: reservation.prefill,
      decodeBytes: reservation.decode,
      totalBytes: total,
      parallel: Int(slots),
      contextLength: length,
      kvBits: bits,
      isLowerBound: length == nil || target.unknownPrecision || uncertainDraft)
  }

}

// MARK: - Model configuration

extension ChatMemoryEstimate {
  struct Model: Decodable {
    let modelType: String
    var dtype: String?
    let torchDtype: String?
    let quantization: JSONValue?
    let tieWordEmbeddings: JSONValue?
    let attentionBias: JSONValue?
    let mlpBias: JSONValue?
    let maxPositionEmbeddings: Int?
    let numHiddenLayers: Int64
    let numAttentionHeads: Int64
    let numKeyValueHeads: Int64?
    let headDim: Int64?
    let ropeParameters: Rope?
    let hiddenSize: Int64
    let vocabSize: Int64
    let intermediateSize: Int64?
    let layerTypes: [String]?
    let fullAttentionInterval: Int64?
    let numExperts: Int64?
    let numExpertsPerTok: Int64?
    let moeIntermediateSize: Int64?
    let sharedExpertIntermediateSize: Int64?
    let indexerHeadDim: Int64?
    let indexerNHeads: Int64?
    let indexerCompressRatio: Int64?
    let indexerBudget: Int64?
    let linearNumKeyHeads: Int64?
    let linearNumValueHeads: Int64?
    let linearKeyHeadDim: Int64?
    let linearValueHeadDim: Int64?
    let linearConvKernelDim: Int64?
    let hcCount: Int64?
    let pleLayerIds: [Int64]?
    let pleConvKernelSize: Int64?
    let ngramSize: Int64?
    let headsPerNgram: Int64?
    let blockSize: Int64?
    let slidingWindow: Int64?
    let useSlidingWindow: JSONValue?
    let maxWindowLayers: Int64?
    let dflashConfig: Drafter?

    struct Drafter: Decodable { let targetLayerIds: [Int64] }
    struct Rope: Decodable { let partialRotaryFactor: Float? }

    func precision(requested: Int?, bounded: Bool, dflash: Bool, gguf: GGUFWorkspace?) throws -> Int
    {
      if dflash, !isQwen4 {
        throw EstimationError.unsupported("DFlash2 requires a Qwen4 MoE target.")
      }
      let native = try Int(elementBytes(gguf: gguf) * Limits.bitsPerByte)
      guard let requested, requested != native else { return native }
      guard Limits.affineBits.contains(requested) else {
        throw EstimationError.unsupported("Use 4 or 8 bits for affine KV compression.")
      }
      if dflash { return native }
      guard !hasIndexer else {
        throw EstimationError.unsupported("Qwen4 requires uncompressed indexer history.")
      }
      // SwiftLM applies affine compression only to simple caches, never rotating caches.
      if bounded { return native }
      return requested
    }

    // KVCacheSimple grows in 256-row steps. RotatingKVCache stops at the requested window.
    func costs(
      tokens: Int64,
      step: Int64,
      bits: Int,
      bounded: Bool,
      dflash: Model?,
      gguf: GGUFWorkspace? = nil,
      options: ChatLoadOptions? = nil,
      promptCaching: Bool = true,
      image: ImageWorkspace? = nil
    ) throws -> Costs {
      let bytes = try elementBytes(gguf: gguf)
      var layout = try cacheLayout(bytes: bytes, stateFormat: options?.stateFormat)
      layout.kvFormat = options?.kvFormat
      let serialBlock = options?.speculation == .dflash ? dflash?.blockSize : nil
      let rotating = bounded && !hasIndexer && layout.kvFormat == nil
      let rows = try targetRows(
        tokens: tokens, bits: bits, rotating: rotating, step: step, dflashBlock: serialBlock)
      let pair = try keyValuePair(bytes: bytes, bits: bits, format: layout.kvFormat)
      let cache = try layout.cacheBytes(
        self, pair: pair, rows: rows, tokens: tokens, step: step, vision: image != nil)
      guard tokens > 0 else { return Costs(cache: cache, prefill: 0, decode: 0) }
      let chunk = min(step, tokens)
      let block = dflash?.blockSize ?? 1
      guard block > 0 else { throw EstimationError.invalid("Use a positive draft block size.") }
      var prefill = try workspace(
        length: chunk, history: tokens, layout: layout, gguf: gguf, bits: bits)
      // Signed INT8 expands its history before the same attention call as BF16.
      let affineCache = layout.kvFormat == nil && Limits.affineBits.contains(bits)
      let vectorRows: Int64 = 8
      let dense = modelType == "qwen2" || modelType == "qwen3"
      if isQwen35 || isFlashNext || (dense && layout.kvFormat != nil), gguf == nil,
        layout.attention > 0, chunk > vectorRows, !affineCache
      {
        let scores = try unfusedAttention(
          self, tokens: tokens, step: chunk, layers: layout.attention)
        let expanded = try packedWorkspace(
          length: chunk, history: tokens, bytes: bytes, bits: bits, format: layout.kvFormat)
        prefill = max(prefill, try sum(scores, expanded))
      }
      if options?.streamExperts == true {
        prefill = try sum(prefill, expertOutputBytes(tokens: chunk, width: hiddenSize))
      } else if gguf == nil, options?.activeKVDiskMB == nil, let llama = try QuantizedLlama(self) {
        prefill = try max(prefill, llama.prefill(rows: chunk))
      }
      let decode = try workspace(
        length: block, history: tokens, layout: layout, gguf: gguf, bits: bits)
      var capture: Int64 = 0
      var replay: Int64 = 0
      var featureRow: Int64 = 0
      if let dflash, let count = dflash.dflashConfig?.targetLayerIds.count {
        guard count > 0, dflash.hiddenSize == hiddenSize, dflash.vocabSize == vocabSize else {
          throw EstimationError.invalid("DFlash2 and target model dimensions do not match.")
        }
        featureRow = try product(Int64(count), hiddenSize, bytes)
        capture = try product(tokens, featureRow)
        let linear = numHiddenLayers - layout.attention
        replay = try sum(layout.fixed, product(block, linear, hiddenSize, hcCount ?? 1, bytes))
      }
      // Cache entries use unpadded lengths and share storage across active slots.
      // Only DFlash2 saves the draft features with the target state.
      var costs = try Costs(
        cache: cache, prefill: prefill, decode: sum(decode, replay), capture: capture)
      if isQwen4 || isQwen35 || layout.kvFormat != nil {
        let line = try sum(
          product(layout.attention, sum(pair, layout.index)), isQwen4 ? featureRow : 0)
        costs.snapshots = try SnapshotCosts(tokens: tokens, row: line, recurrent: layout.fixed)
        if promptCaching {
          try costs.stageCheckpoints(tokens: tokens, step: step, layout: layout, options: options)
        }
      }
      if let image { costs.prefill = try image.prefillBytes(text: costs.prefill) }
      return costs
    }

    func keyValuePair(
      bytes: Int64, bits: Int, format: ChatLoadOptions.KVFormat? = nil
    ) throws -> Int64 {
      let elements = try product(Limits.pair, heads, dimension)
      switch format {
      case .bf16: return try product(elements, Limits.halfBytes)
      case .int8: return try sum(elements, product(Limits.pair, heads, Limits.floatBytes))
      case nil: break
      case .nvfp4:
        // NVFP4 stores two values per byte and one E4M3 scale per 16 values.
        return try sum(elements / Limits.pair, elements / Limits.nvGroup)
      }
      guard Limits.affineBits.contains(bits) else { return try product(elements, bytes) }
      guard let group = Limits.groupSizes.first(where: { dimension.isMultiple(of: $0) }) else {
        throw EstimationError.unsupported("Affine KV compression requires 32-element head groups.")
      }
      // Each affine group stores a scale and bias in the original activation type.
      return try sum(
        product(elements / Limits.bitsPerByte, Int64(bits)),
        product(elements / group, Limits.pair, bytes))
    }

    func cacheLayout(bytes: Int64, stateFormat: ChatLoadOptions.StateFormat? = nil) throws -> Layout
    {
      let plain = Layout(attention: numHiddenLayers, index: 0, fixed: 0)
      guard isQwen35 || hasIndexer else { return plain }
      let recurrent = try recurrentLayers()
      if isQwen35, recurrent == 0 { return plain }
      guard let linearNumKeyHeads, let linearNumValueHeads, let linearKeyHeadDim,
        let linearValueHeadDim, let linearConvKernelDim
      else {
        if isQwen35 {
          throw EstimationError.unsupported("Incomplete Qwen3.5 recurrent dimensions.")
        }
        throw EstimationError.invalid("Incomplete Qwen4 recurrent dimensions.")
      }
      guard linearNumKeyHeads > 0, linearNumValueHeads > 0, linearKeyHeadDim > 0,
        linearValueHeadDim > 0, linearConvKernelDim > 0,
        linearNumValueHeads.isMultiple(of: linearNumKeyHeads)
      else {
        throw EstimationError.invalid("Invalid recurrent state dimensions.")
      }
      let values = try product(linearNumValueHeads, linearValueHeadDim)
      let channels = try sum(
        product(Limits.pair, linearNumKeyHeads, linearKeyHeadDim), values)
      let convolution = try product(channels, linearConvKernelDim - 1, bytes)
      let stateBytes = stateFormat == .bf16 ? Limits.halfBytes : Limits.floatBytes
      let state = try product(linearNumValueHeads, linearKeyHeadDim, linearValueHeadDim, stateBytes)
      let fixed = try product(recurrent, sum(convolution, state))
      // Gated delta expands one BF16 state matrix to FP32 for the current layer.
      let cast = try stateFormat == .bf16 && recurrent > 0 ? product(state, Limits.pair) : 0
      // The QKV, Z, B and A projections have different widths from full attention.
      let width = try sum(channels, values, product(Limits.pair, linearNumValueHeads))
      if isQwen35 {
        return Layout(
          attention: numHiddenLayers - recurrent,
          index: 0,
          fixed: fixed,
          linearWidth: width,
          stateCast: cast)
      }
      guard let indexerHeadDim, indexerHeadDim > 0, let hcCount else {
        throw EstimationError.invalid("Qwen4 requires its indexer and stream dimensions.")
      }
      // Flash-Next adds pooled keys or image positions separately from the raw indexer keys.
      return try Layout(
        attention: numHiddenLayers - recurrent,
        index: product(isFlashNext ? 1 : Limits.pair, indexerHeadDim, bytes),
        fixed: sum(fixed, embeddingHistory(bytes: bytes, streams: hcCount)),
        linearWidth: isFlashNext ? width : 0,
        stateCast: cast)
    }

    private func embeddingHistory(bytes: Int64, streams: Int64) throws -> Int64 {
      guard let pleLayerIds, !pleLayerIds.isEmpty else { return 0 }
      guard let ngramSize, ngramSize > 1, let pleConvKernelSize, pleConvKernelSize > 0 else {
        throw EstimationError.invalid("Qwen4 requires n-gram and embedding convolution sizes.")
      }
      let history = try product(ngramSize, pleConvKernelSize - 1, hiddenSize, streams, bytes)
      let ids = try product(ngramSize - 1, Int64(MemoryLayout<Int32>.size))
      return try product(Int64(pleLayerIds.count), sum(history, ids))
    }

    // Use the largest working set among layer projections, attention, and vocabulary output.
    private func feedForwardWidth() throws -> Int64 {
      guard isFlashNext || (isQwen35 && (modelType.contains("_moe") || (numExperts ?? 0) > 0))
      else {
        return intermediateSize ?? 0
      }
      guard let numExperts, let numExpertsPerTok, let moeIntermediateSize,
        let sharedExpertIntermediateSize
      else {
        throw EstimationError.unsupported("Incomplete Qwen expert dimensions.")
      }
      guard numExpertsPerTok > 0, numExpertsPerTok <= numExperts, moeIntermediateSize > 0,
        sharedExpertIntermediateSize > 0
      else {
        throw EstimationError.invalid("Invalid Qwen expert dimensions.")
      }
      return try max(
        numExperts, sharedExpertIntermediateSize, product(numExpertsPerTok, moeIntermediateSize))
    }

    private func packedWorkspace(
      length: Int64, history: Int64, bytes: Int64, bits: Int, format: ChatLoadOptions.KVFormat?
    ) throws -> Int64 {
      if format == .bf16 || format == .int8 {
        let precision = format == .int8 ? Limits.floatBytes : bytes
        return try product(Limits.pair, heads, dimension, history, precision)
      }
      guard Limits.affineBits.contains(bits) else { return 0 }
      // MLX dequantizes a full K/V pair for fused prefill. Short final chunks and
      // other head widths use quantized matmul and materialize attention scores.
      let fused = Limits.FusedHeadWidth(rawValue: dimension) != nil && length >= Limits.fusedMinimum
      let queries = fused ? Limits.fusedMinimum - 1 : length
      let scores = try product(queries, numAttentionHeads, history, bytes)
      guard fused else { return scores }
      return try max(scores, product(Limits.pair, heads, dimension, history, bytes))
    }

    private func workspace(
      length: Int64, history: Int64, layout: Layout, gguf: GGUFWorkspace?, bits: Int
    ) throws -> Int64 {
      let bytes = try elementBytes(gguf: gguf)
      // Metal retains input buffers until each command finishes. Budget one set
      // of layer casts per forward pass, including overlap with the output projection.
      let live = try sum(gguf?.layerCasts ?? 0, product(length, hiddenSize, hcCount ?? 1, bytes))
      let queryHeads = try product(numAttentionHeads, hasIndexer || isQwen35 ? Limits.pair : 1)
      let fullWidth = try product(sum(queryHeads, product(Limits.pair, heads)), dimension)
      let width = max(layout.linearWidth, layout.attention > 0 ? fullWidth : 0)
      let temporary = try packedWorkspace(
        length: length, history: history, bytes: bytes, bits: bits, format: layout.kvFormat)
      let projections = try sum(product(length, width, bytes), max(temporary, layout.stateCast))
      let outputBytes = gguf?.float32Output == true ? Limits.floatBytes : bytes
      let logits = try sum(product(length, vocabSize, outputBytes), gguf?.outputCasts ?? 0)
      let feedForward = try product(length, feedForwardWidth(), bytes)
      // A row lookup finishes before the layer uses the decoded embeddings.
      let lookup = try gguf?.embeddingWorkspace(length) ?? 0
      guard hasIndexer else { return try sum(live, max(lookup, projections, logits, feedForward)) }
      guard let indexerCompressRatio, indexerCompressRatio > 0, let indexerNHeads,
        indexerNHeads > 0,
        let indexerBudget, indexerBudget > 0
      else {
        throw EstimationError.invalid("Qwen4 requires its indexer budget, ratio, and head count.")
      }
      let blocks = history / indexerCompressRatio
      var attention = projections
      if history > indexerBudget, isFlashNext || blocks > indexerBudget / indexerCompressRatio {
        let scores = try product(length, indexerNHeads, blocks, Limits.floatBytes)
        let selection =
          try length == 1 && !isFlashNext
          ? product(
            sum(indexerBudget, history % indexerCompressRatio), Limits.pair, heads, dimension, bytes
          )
          : product(length, history)
        attention = try sum(projections, max(scores, selection))
      }
      return try sum(live, max(lookup, logits, attention, feedForward))
    }

    func draftCosts(tokens: Int64, step: Int64, bounded: Bool, dflash: Bool) throws -> Costs {
      let bytes = try elementBytes()
      let bits = Int(bytes * Limits.bitsPerByte)
      guard dflash else {
        let base = try costs(
          tokens: tokens,
          step: step,
          bits: bits,
          bounded: bounded,
          dflash: nil,
          promptCaching: false)
        guard try QuantizedLlama(self) != nil else { return base }
        return try base.includingHistory(self, tokens: tokens, bits: bits, diskStep: nil)
      }
      guard let slidingWindow, slidingWindow > 0, let blockSize, blockSize > 1 else {
        throw EstimationError.invalid("DFlash2 requires its attention window and block size.")
      }
      guard tokens > 0 else { return Costs(cache: 0, prefill: 0, decode: 0) }
      let pair = try keyValuePair(bytes: bytes, bits: bits)
      let cache = try product(min(slidingWindow, tokens), numHiddenLayers, pair)
      // The first draft projects all captured prompt features before trimming each cache.
      let prefill = try product(tokens, sum(product(hiddenSize, bytes), pair))
      let decode = try product(blockSize - 1, vocabSize, Limits.floatBytes)
      return Costs(cache: cache, prefill: prefill, decode: decode)
    }
  }
}
