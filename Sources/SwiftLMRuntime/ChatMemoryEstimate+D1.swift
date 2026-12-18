//
//  ChatMemoryEstimate+D1.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXDecisions
import MLXLMCommon
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "D1Memory")

extension ChatMemoryEstimate {
  public static func estimateD1(
    directory: URL,
    modelBytes: Int64,
    contextLength: Int?,
    options: ChatLoadOptions?
  ) throws -> ChatMemoryEstimate? {
    let file = directory.appendingPathComponent("config.json")
    guard FileManager.default.fileExists(atPath: file.path) else { return nil }
    let metadata = try Data(contentsOf: file, options: .mappedIfSafe)
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    let family = try decoder.decode(D1Family.self, from: metadata)
    let omniAudio =
      try family.modelType == "lfm3_omni"
      ? ModelCatalog.inspectD1OmniAudio(configuration: metadata, directory: directory) : nil
    if omniAudio == nil {
      guard try DecisionModelFactory.supportsD1(configuration: metadata) else { return nil }
    }
    try validateD1(directory, options: options)
    let omni =
      try family.modelType == "d1_omni" ? decoder.decode(D1OmniMetadata.self, from: metadata) : nil
    let config =
      try omni == nil && omniAudio == nil
      ? decoder.decode(D1Metadata.self, from: metadata) : nil
    guard
      let maximum = omniAudio?.contextLength ?? omni?.maximum ?? config?.text.maxPositionEmbeddings
    else {
      throw EstimationError.invalid("Check the D1 context length.")
    }
    let length = min(contextLength ?? maximum, maximum)
    let step = min(options?.prefillSize ?? Limits.defaultPrefill, length)
    guard modelBytes > 0, length > 0, step > 0 else {
      throw EstimationError.invalid("Check the D1 model size, context and prefill size.")
    }
    let budget = D1Budget(
      tokens: Int64(length), step: Int64(step), images: options?.languageOnly != true)
    let costs: D1Budget.Costs
    if let omniAudio {
      costs = try budget.omniAudioCosts(omniAudio)
    } else if let omni {
      costs = try budget.omniCosts(omni)
    } else if let config {
      costs = try budget.costs(config, metadata: metadata, directory: directory, decoder: decoder)
    } else {
      throw EstimationError.invalid("Check the D1 model metadata.")
    }
    let total = try sum(modelBytes, costs.cache, costs.prefill)
    log.debug("decision.d1_estimated bytes=\(total, privacy: .public)")
    return ChatMemoryEstimate(
      modelBytes: modelBytes,
      allocatorPaddingBytes: nil,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: costs.cache,
      draftCacheBytes: 0,
      promptSnapshotBytes: nil,
      historySnapshotBytes: nil,
      prefillBytes: costs.prefill,
      decodeBytes: 0,
      totalBytes: total,
      parallel: 1,
      contextLength: length,
      kvBits: Int(costs.bytes * Limits.bitsPerByte),
      isLowerBound: false)
  }

  private struct D1Family: Decodable {
    let modelType: String?

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
    }
  }

  private static func validateD1(_ directory: URL, options: ChatLoadOptions?) throws {
    let conflicts = [
      "joint_head_config.json", "joint_head.safetensors", "decision_config.json",
      "readout.safetensors",
    ]
    for filename in conflicts
    where FileManager.default.fileExists(atPath: directory.appendingPathComponent(filename).path) {
      throw EstimationError.invalid("Remove \(filename) from the D1 checkpoint.")
    }
    guard let options else { return }
    guard (options.parallel ?? 1) == 1, !options.preemption, options.cluster == nil,
      options.speculation == nil, options.draftModel == nil, options.adapter == nil,
      !options.streamExperts, options.prefillBackend == nil || options.prefillBackend == .mlx
    else {
      throw EstimationError.invalid("Use one D1 slot with native MLX prefill and without adapters.")
    }
    guard !options.turboKV, options.kvBits == nil, options.kvFormat == nil,
      options.recurrentSnapshot != .int8, options.stateFormat != .bf16,
      options.activeKVDiskMB == nil, (options.promptCacheDiskMB ?? 0) == 0,
      (options.promptCacheEntries ?? 1) == 1
    else { throw EstimationError.invalid("Disable D1 cache compression and prompt snapshots.") }
  }

  struct D1Text: Decodable {
    let maxPositionEmbeddings: Int
    let layerTypes: [String]?
    let fullAttention: [Int]?
    let multiplier: Double?
    let dtype: String?

    enum CodingKeys: String, CodingKey {
      case maxPositionEmbeddings = "max_position_embeddings"
      case layerTypes = "layer_types"
      case fullAttention = "full_attn_idxs"
      case multiplier = "block_ffn_dim_multiplier"
      case dtype
    }
  }

  struct D1Metadata: Decodable {
    let modelType: String
    let dtype: String?
    let text: D1Text
    let groupSize: Int?
    let imagePixels: Int64?

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case dtype
      case text = "text_config"
      case groupSize = "d1_set_size"
      case imagePixels = "d1_vision_max_pixels"
    }

    func precision() throws -> Int64 {
      switch text.dtype ?? dtype {
      case "float16", "bfloat16", "half": Limits.halfBytes
      case nil, "float32": Limits.floatBytes
      default: throw EstimationError.invalid("Check the D1 activation type.")
      }
    }
  }

  struct D1Budget {
    let tokens: Int64
    let step: Int64
    let images: Bool

    static let questions: Int64 = 64
    static let choices: Int64 = 255
    static let projections: Int64 = 3

    struct Costs {
      let cache: Int64
      let prefill: Int64
      let bytes: Int64
    }

    func costs(_ config: D1Metadata, metadata: Data, directory: URL, decoder: JSONDecoder) throws
      -> Costs
    {
      let precision = try config.precision()
      if config.modelType == "lfm3_vl" {
        let model = try decoder.decode(D1SetModel.self, from: metadata)
        let media = try setVision(model, config: config, directory: directory)
        let defaultSize = 4
        let size = min(Self.questions, Int64(config.groupSize ?? defaultSize))
        let work = try setWorkspace(model.text, size: size)
        return Costs(cache: 0, prefill: try sum(media, work), bytes: precision)
      }
      let model = try decoder.decode(LFM2VLConfiguration.self, from: metadata)
      let text = model.textConfiguration
      let layers = try attentionLayers(text, settings: config.text)
      let cache = try branchCache(text, layers: layers, bytes: precision)
      let media = try branchVision(model, directory: directory)
      let work = try branchWorkspace(text, settings: config.text)
      return Costs(cache: cache, prefill: try sum(media, work), bytes: precision)
    }

    private func attentionLayers(
      _ text: LFM2VLConfiguration.TextConfiguration, settings: D1Text
    ) throws -> Int64 {
      guard text.modelType == "lfm2", text.hiddenSize > 0, text.hiddenLayers > 0,
        text.vocabularySize > 0, text.blockDim == text.hiddenSize, text.convLCache > 0,
        text.attentionHeads > 0, text.kvHeads > 0,
        text.hiddenSize.isMultiple(of: text.attentionHeads),
        text.attentionHeads.isMultiple(of: text.kvHeads)
      else { throw EstimationError.invalid("Check the D1 LFM2 text dimensions.") }
      if let types = settings.layerTypes {
        guard types.count == text.hiddenLayers,
          types.allSatisfy({ $0 == "conv" || $0 == "full_attention" })
        else { throw EstimationError.invalid("Check the LFM2 layer schedule.") }
      }
      // LFM2 uses full attention everywhere when the checkpoint omits both schedules.
      if settings.fullAttention == nil, settings.layerTypes == nil {
        return Int64(text.hiddenLayers)
      }
      let schedule = text.fullAttnIdxs
      guard !schedule.isEmpty, Set(schedule).count == schedule.count,
        schedule.allSatisfy({ (0..<text.hiddenLayers).contains($0) })
      else { throw EstimationError.invalid("Check the LFM2 attention layer indices.") }
      return Int64(schedule.count)
    }

    private func branchCache(
      _ text: LFM2VLConfiguration.TextConfiguration, layers: Int64, bytes: Int64
    ) throws -> Int64 {
      let width = Int64(text.hiddenSize / text.attentionHeads)
      let keys = try product(width, Int64(text.kvHeads), bytes)
      // The prefix survives each group. Every copy can end on a partial KV allocation.
      let rows = try sum(tokens, Limits.cacheStep - 1)
      let count = min(Self.questions, step)
      let tiled = try sum(tokens, product(count, Limits.cacheStep - 1))
      let history = try product(layers, Limits.pair, keys, sum(rows, tiled))
      let conv = try product(
        Int64(text.hiddenLayers) - layers,
        Int64(text.convLCache - 1),
        Int64(text.hiddenSize),
        bytes,
        sum(count, 1))
      return try sum(history, conv)
    }

    private func branchWorkspace(
      _ text: LFM2VLConfiguration.TextConfiguration, settings: D1Text
    ) throws -> Int64 {
      let hidden = Int64(text.hiddenSize)
      let heads = Int64(text.attentionHeads)
      let intermediate = try feedForwardWidth(text, multiplier: settings.multiplier ?? 1)
      // A single long branch runs in one pass even if it exceeds the batching budget.
      let work = try layerWork(
        hidden: hidden, intermediate: intermediate, queries: hidden, rows: tokens)
      let scores = try attentionWork(
        heads: heads, dimension: hidden / heads, queries: tokens, keys: tokens)
      let vocabulary = Int64(text.vocabularySize)
      let groups = min(Self.questions, step)
      let logits = try product(Self.projections, groups, vocabulary, Limits.floatBytes)
      let columns = min(vocabulary, try product(Self.questions, Self.choices, Limits.pair))
      let answers = try product(Self.questions, columns, Limits.floatBytes, Limits.pair)
      return try sum(work, scores, logits, answers)
    }

    private func feedForwardWidth(
      _ text: LFM2VLConfiguration.TextConfiguration, multiplier: Double
    ) throws -> Int64 {
      let width = Int64(text.blockFFDim)
      let multiple = Int64(text.blockMultipleOf)
      guard width > 0, multiple > 0, multiplier > 0 else {
        throw EstimationError.invalid("Check the D1 feed-forward dimensions.")
      }
      guard text.blockAutoAdjustFFDim else { return width }
      let reduced = try product(Limits.pair, width) / Self.projections
      guard let scaled = Int64(exactly: (Double(reduced) * multiplier).rounded(.down)), scaled > 0
      else { throw EstimationError.invalid("Check the D1 feed-forward multiplier.") }
      return try product(sum(scaled, multiple - 1) / multiple, multiple)
    }

    func setWorkspace(_ text: LFM3Configuration, size: Int64) throws -> Int64 {
      let hidden = Int64(text.hiddenSize)
      let heads = Int64(text.attentionHeads)
      let query = try product(heads, Int64(text.headDim))
      let work = try layerWork(
        hidden: hidden, intermediate: Int64(text.intermediateSize), queries: query, rows: tokens)
      // Full attention sees the entire group. Sliding attention reads a subset of these keys.
      let tileLimit: Int64 = 256
      let maskLimit: Int64 = 8_388_608
      let tile = min(step, tileLimit, max(1, maskLimit / tokens))
      let mask = try product(tile, tokens, Limits.floatBytes)
      let scores = try attentionWork(
        heads: heads, dimension: Int64(text.headDim), queries: tile, keys: tokens)
      // Each slot gathers the tied embeddings for up to two spellings per option.
      let columns = min(Int64(text.vocabularySize), try product(Self.choices, Limits.pair))
      let readout = try product(size, columns, sum(hidden, 1), Limits.floatBytes)
      return try sum(work, mask, scores, readout)
    }

    func layerWork(hidden: Int64, intermediate: Int64, queries: Int64, rows: Int64) throws -> Int64
    {
      // Reserve residuals, normalized inputs, Q/K/V, attention and the three SwiGLU buffers.
      let inputs = try product(Self.projections, hidden)
      let attention = try product(sum(Self.projections, Limits.pair), queries)
      let feedForward = try product(Self.projections, intermediate)
      return try product(rows, sum(inputs, attention, feedForward), Limits.floatBytes)
    }

    func attentionWork(heads: Int64, dimension: Int64, queries: Int64, keys: Int64) throws -> Int64
    {
      let fused = Limits.FusedHeadWidth(rawValue: dimension) != nil
      let rows = fused ? min(queries, Limits.fusedMinimum - 1) : queries
      return try product(rows, keys, heads, Limits.pair, Limits.floatBytes)
    }
  }
}
