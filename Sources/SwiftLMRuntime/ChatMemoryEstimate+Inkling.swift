//
//  ChatMemoryEstimate+Inkling.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "InklingMemory")

extension ChatMemoryEstimate {
  struct InklingMetadata: Decodable {
    struct Text: Decodable {
      let hiddenSize: Int64
      let vocabSize: Int64
      let numHiddenLayers: Int
      let layerTypes: [String]
      let mlpLayerTypes: [String]
      let maxPositionEmbeddings: Int
      let numAttentionHeads: Int64
      let numKeyValueHeads: Int64
      let headDim: Int64
      let swaNumAttentionHeads: Int64
      let swaNumKeyValueHeads: Int64
      let swaHeadDim: Int64
      let relExtent: Int64
      let slidingWindowSize: Int64
      let sconvKernelSize: Int64
      let denseIntermediateSize: Int64
      let nSharedExperts: Int64?
    }

    struct Vision: Decodable {
      let patchSize: Int64
      let temporalPatchSize: Int64
      let numChannels: Int64
    }

    struct Audio: Decodable {
      let nMelBins: Int64
    }

    let modelType: String
    let architectures: [String]
    let textConfig: Text
    let visionConfig: Vision
    let audioConfig: Audio
    let quantization: JSONValue?
    let quantizationConfig: JSONValue?

    func validate(packed: Bool) throws {
      let text = textConfig
      let vision = visionConfig
      guard InklingModelAdmission.modelTypes.contains(modelType),
        architectures == ["InklingForConditionalGeneration"],
        quantization == nil, packed || quantizationConfig == nil
      else {
        throw EstimationError.invalid(
          "Use a supported first-generation Inkling checkpoint.")
      }
      guard text.numHiddenLayers > 0, text.layerTypes.count == text.numHiddenLayers,
        text.layerTypes.allSatisfy({ $0 == "full_attention" || $0 == "hybrid_sliding" }),
        text.mlpLayerTypes.count == text.numHiddenLayers,
        packed || text.mlpLayerTypes.allSatisfy({ $0 == "dense" }),
        text.hiddenSize > 0, text.vocabSize > 0, text.maxPositionEmbeddings > 0,
        text.sconvKernelSize > 0, text.denseIntermediateSize > 0,
        text.relExtent > 0, text.slidingWindowSize > 0,
        vision.patchSize > 0, vision.temporalPatchSize > 0, vision.numChannels > 0,
        audioConfig.nMelBins > 0
      else { throw EstimationError.invalid("Check the Inkling checkpoint dimensions.") }
      for (heads, keys, width) in [
        (text.numAttentionHeads, text.numKeyValueHeads, text.headDim),
        (text.swaNumAttentionHeads, text.swaNumKeyValueHeads, text.swaHeadDim),
      ] {
        guard heads > 0, keys > 0, width > 0, heads.isMultiple(of: keys) else {
          throw EstimationError.invalid("Check the Inkling attention head dimensions.")
        }
      }
    }

    func cacheBytes(tokens: Int64) throws -> Int64 {
      let text = textConfig
      let bytes = Limits.floatBytes
      let bits = Int(bytes * Limits.bitsPerByte)
      let rows = try cacheRows(tokens, bits: bits)
      return try text.layerTypes.reduce(0) { total, layer in
        let sliding = layer == "hybrid_sliding"
        let keys = sliding ? text.swaNumKeyValueHeads : text.numKeyValueHeads
        let width = sliding ? text.swaHeadDim : text.headDim
        let kvWidth = try product(keys, width)
        let attention = try product(rows, kvWidth, Limits.pair, bytes)
        let history = try product(
          text.sconvKernelSize - 1, sum(kvWidth, text.hiddenSize), Limits.pair, bytes)
        return try sum(total, attention, history)
      }
    }

    func workspace(tokens: Int64, chunk: Int64, expertWidth: Int64) throws -> Int64 {
      let text = textConfig
      let bytes = Limits.floatBytes
      let heads = max(text.numAttentionHeads, text.swaNumAttentionHeads)
      let extent = max(text.relExtent, text.slidingWindowSize)
      let temporaryBuffers: Int64 = 4
      let attention = try product(
        chunk, heads, sum(extent, product(tokens, temporaryBuffers)), bytes)
      let width = max(text.hiddenSize, text.denseIntermediateSize, expertWidth)
      let hidden = try product(chunk, width, temporaryBuffers, bytes)
      let logits = try product(chunk, text.vocabSize, bytes)
      return try sum(attention, hidden, logits)
    }

    func mediaBytes(tokens: Int64) throws -> Int64 {
      let vision = visionConfig
      let visual = try product(
        vision.patchSize, vision.patchSize, vision.temporalPatchSize, vision.numChannels)
      let perToken = try sum(visual, audioConfig.nMelBins, textConfig.hiddenSize)
      let overlappingMediaBuffers: Int64 = 4
      return try product(tokens, perToken, Limits.floatBytes, overlappingMediaBuffers)
    }
  }

  static func estimateInkling(model: ModelDescriptor, config: ModelLoadConfig, metadata: Data)
    throws -> Self
  {
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let (profile, packedExpertWidth) = try inklingMemoryGeometry(metadata, in: directory)
    let options = config.chat
    guard (options?.parallel ?? 1) == 1, options?.preemption != true, options?.cluster == nil,
      options?.speculation == nil, options?.draftModel == nil, options?.adapter == nil,
      options?.languageOnly != true, (config.draftBytes ?? 0) == 0,
      options?.streamExperts != true,
      options?.prefillBackend == nil || options?.prefillBackend == .mlx,
      options?.turboKV != true, options?.kvBits == nil, options?.kvFormat == nil,
      options?.stateFormat == nil, options?.recurrentSnapshot == nil,
      options?.activeKVDiskMB == nil,
      (options?.promptCacheDiskMB ?? 0) == 0, (options?.promptCacheEntries ?? 1) == 1
    else {
      throw EstimationError.invalid("Use one Inkling slot with native MLX caches and prefill.")
    }
    let maximum = profile.textConfig.maxPositionEmbeddings
    let length = config.contextLength ?? maximum
    let step = options?.prefillSize ?? Limits.defaultPrefill
    guard (1...maximum).contains(length), step > 0 else {
      throw EstimationError.invalid("Check the Inkling context and prefill size.")
    }
    let sizes = try inklingWeightSizes(in: directory, packed: packedExpertWidth != nil)
    let weights = try sizes.reduce(0) { try sum($0, $1) }
    let padding = try allocatorPadding(sizes, pageSize: Int64(getpagesize()))
    let tokens = Int64(length)
    let cache = try profile.cacheBytes(tokens: tokens)
    let prefill = try sum(
      profile.workspace(
        tokens: tokens,
        chunk: Int64(min(length, step)),
        expertWidth: packedExpertWidth ?? 0),
      profile.mediaBytes(tokens: tokens))
    let decode = try profile.workspace(
      tokens: tokens, chunk: 1, expertWidth: packedExpertWidth ?? 0)
    let resident = try sum(weights, padding)
    let total = try sum(resident, max(resident, sum(cache, max(prefill, decode))))
    log.debug("inkling.memory_estimated bytes=\(total, privacy: .public)")
    return Self(
      modelBytes: weights,
      allocatorPaddingBytes: padding,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: cache,
      draftCacheBytes: 0,
      promptSnapshotBytes: nil,
      historySnapshotBytes: nil,
      prefillBytes: prefill,
      decodeBytes: decode,
      totalBytes: total,
      parallel: 1,
      contextLength: length,
      kvBits: Int(Limits.floatBytes * Limits.bitsPerByte),
      isLowerBound: true)
  }

  private static func inklingMemoryGeometry(_ metadata: Data, in directory: URL)
    throws -> (InklingMetadata, Int64?)
  {
    let processor = try Data(contentsOf: directory.appendingPathComponent("processor_config.json"))
    let admitted = try InklingModelAdmission.mediaProfile(
      configuration: metadata,
      processor: processor,
      directory: directory)
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let profile = try decoder.decode(InklingMetadata.self, from: admitted.configuration)
    try profile.validate(packed: admitted.packedExperts != nil)
    guard let packed = admitted.packedExperts else { return (profile, nil) }
    guard let shared = profile.textConfig.nSharedExperts, shared > 0 else {
      throw EstimationError.invalid("Check the Inkling shared expert count.")
    }
    let selected = try sum(Int64(packed.expertsPerToken), shared)
    let width = try product(selected, Int64(packed.intermediateSize))
    return (profile, width)
  }

  private static func inklingWeightSizes(in directory: URL, packed: Bool) throws -> [Int64] {
    let tensors = try safetensorSizes(in: directory) { name, dtype, _, _ in
      guard let dtype,
        ["F32", "F16", "BF16"].contains(dtype)
          || (packed && inklingPackedTensor(name, dtype: dtype))
      else {
        throw EstimationError.invalid("Check the Inkling tensor precision for \(name).")
      }
    }
    guard tensors.keys.contains("model.llm.embed.weight"),
      tensors.keys.contains("model.visual.layers.linear_0.weight"),
      tensors.keys.contains("model.audio.encoder.weight")
    else { throw EstimationError.invalid("Supply the Inkling text, image and audio weights.") }
    return Array(tensors.values)
  }

  private static func inklingPackedTensor(_ name: String, dtype: String) -> Bool {
    ["w13_weight", "w2_weight"].contains { weight in
      let tensor = ".mlp.experts." + weight
      return (dtype == "U8" && name.hasSuffix(tensor))
        || (dtype == "F8_E4M3" && name.hasSuffix(tensor + ".scale"))
        || (["I32", "I64"].contains(dtype) && name.hasSuffix(tensor + ".original_shape"))
    }
  }
}
