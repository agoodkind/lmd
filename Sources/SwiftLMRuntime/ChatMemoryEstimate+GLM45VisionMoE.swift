//
//  ChatMemoryEstimate+GLM45VisionMoE.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "GLM45VisionMoEMemory")

extension ChatMemoryEstimate {
  static func isGLM45VisionMoE(_ metadata: Data) -> Bool {
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    do {
      return try decoder.decode(Discriminator.self, from: metadata).modelType == "glm4v_moe"
    } catch {
      log.debug(
        "glm45v.unrecognized_metadata error=\(error.localizedDescription, privacy: .public)")
      return false
    }
  }

  static func estimateGLM45VisionMoE(
    model: ModelDescriptor, config: ModelLoadConfig, metadata: Data
  ) throws -> Self {
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    let geometry = try decoder.decode(Glm4VMoEConfiguration.self, from: metadata)
    let processor = try decoder.decode(
      GlmOcrProcessorConfiguration.self,
      from: Data(contentsOf: directory.appendingPathComponent("preprocessor_config.json")))
    try geometry.validate(processor: processor)
    let budget = GLM45VisionMoEBudget(
      geometry: geometry,
      imagePixels: Int64(processor.maxPixels),
      pageSize: Int64(getpagesize()))
    return try budget.estimate(directory: directory, load: config)
  }

  struct GLM45VisionMoEBudget {
    let geometry: Glm4VMoEConfiguration
    let imagePixels: Int64
    let pageSize: Int64
    private static let projections: Int64 = 3
    private static let residuals: Int64 = 4

    private struct WeightBudget {
      let payload: Int64
      let padding: Int64
      let elementBytes: Int64
      let stack: Int64
    }

    func estimate(directory: URL, load: ModelLoadConfig) throws -> ChatMemoryEstimate {
      let options = load.chat
      let length = min(
        load.contextLength ?? geometry.maxPositionEmbeddings, geometry.maxPositionEmbeddings)
      let slots = Int64(options?.parallel ?? 1)
      let step = Int64(options?.prefillSize ?? Limits.defaultPrefill)
      let snapshots = Int64(options?.promptCacheEntries ?? 1)
      guard length > 0, slots > 0, step > 0, snapshots >= 0,
        options?.languageOnly != true, options?.draftModel == nil, options?.speculation == nil,
        options?.streamExperts != true, options?.preemption != true,
        options?.kvBits == nil, options?.kvFormat == nil, options?.turboKV != true,
        options?.stateFormat != .bf16, options?.recurrentSnapshot != .int8,
        (options?.promptCacheDiskMB ?? 0) == 0, options?.activeKVDiskMB == nil,
        options?.cluster == nil, options?.prefillBackend == nil || options?.prefillBackend == .mlx
      else {
        throw EstimationError.invalid("Use ordinary GLM-4.5V image generation with native caches.")
      }
      let weights = try weightBudget(directory)
      let tokens = Int64(length)
      let cache = try cacheBytes(tokens: tokens, bytes: weights.elementBytes)
      let pixels = try patchBytes(tokens: tokens)
      let work = try Costs(
        cache: cache,
        prefill: sum(
          cache, textWorkspace(rows: min(tokens, step)), visionWorkspace(tokens: tokens)),
        decode: sum(cache, textWorkspace(rows: 1), pixels))
      let reservation = try work.reservation(slots: slots, suspended: 0, draft: nil)
      let retained = try product(cache, snapshots)
      let execution = try sum(reservation.total, retained)
      // Stacking an unfused layer can overlap the incoming tensors and their destination.
      let total = try sum(weights.payload, weights.padding, max(execution, weights.stack))
      log.debug("glm45v.estimated bytes=\(total, privacy: .public)")
      return ChatMemoryEstimate(
        modelBytes: weights.payload,
        allocatorPaddingBytes: weights.padding,
        outputCastBytes: nil,
        layerCastBytes: nil,
        draftBytes: 0,
        cacheBytes: reservation.target,
        draftCacheBytes: 0,
        promptSnapshotBytes: retained,
        historySnapshotBytes: nil,
        prefillBytes: reservation.prefill,
        decodeBytes: reservation.decode,
        totalBytes: total,
        parallel: Int(slots),
        contextLength: length,
        kvBits: Int(weights.elementBytes * Limits.bitsPerByte),
        isLowerBound: false)
    }

    func cacheBytes(tokens: Int64, bytes: Int64) throws -> Int64 {
      let text = geometry.textGeometry
      let blocks = try sum(tokens, Limits.cacheStep - 1) / Limits.cacheStep
      return try product(
        blocks,
        Limits.cacheStep,
        Int64(text.layers),
        Int64(text.keyValueHeads),
        Int64(text.headDimension),
        Limits.pair,
        bytes)
    }

    func textWorkspace(rows: Int64) throws -> Int64 {
      let text = geometry.textGeometry
      let heads = Int64(text.queryHeads)
      let width = Int64(text.headDimension)
      let qkv = try product(
        rows, width, sum(heads, product(Int64(text.keyValueHeads), Limits.pair)), Limits.floatBytes)
      let attention = try product(rows, heads, width, Limits.floatBytes, Limits.pair)
      let residualBytes = try product(
        rows, Int64(text.hiddenSize), Self.residuals, Limits.floatBytes)
      let intermediate = try product(
        rows, Int64(text.feedForwardWidth), Self.projections, Limits.floatBytes)
      let experts = try product(
        rows, Int64(text.expertsPerToken), Int64(text.hiddenSize), Limits.floatBytes)
      let logits = try product(rows, Int64(text.vocabularySize), Limits.floatBytes)
      return try sum(qkv, attention, residualBytes, intermediate, experts, logits)
    }

    private func patchCount(tokens: Int64) throws -> Int64 {
      let vision = geometry.vision
      let patchArea = try product(Int64(vision.patchSize), Int64(vision.patchSize))
      let mergedArea = try product(Int64(vision.spatialMergeSize), Int64(vision.spatialMergeSize))
      return try min(imagePixels / patchArea, product(tokens, mergedArea))
    }

    private func patchBytes(tokens: Int64) throws -> Int64 {
      let vision = geometry.vision
      return try product(
        patchCount(tokens: tokens),
        Int64(vision.patchSize),
        Int64(vision.patchSize),
        Int64(vision.inChannels),
        Int64(vision.temporalPatchSize),
        Limits.floatBytes)
    }

    private func visionWorkspace(tokens: Int64) throws -> Int64 {
      let vision = geometry.vision
      let patches = try patchCount(tokens: tokens)
      let mergeArea = try product(Int64(vision.spatialMergeSize), Int64(vision.spatialMergeSize))
      let imageTokens = patches / mergeArea
      let width = Int64(vision.hiddenSize)
      let heads = Int64(vision.numHeads)
      let head = width / heads
      let scores =
        try Limits.FusedHeadWidth(rawValue: head) == nil
        ? product(heads, patches, patches, Self.projections, Limits.floatBytes) : 0
      let positional = try product(patches, width, Self.residuals, Limits.floatBytes)
      let qkv = try product(patches, width, Self.projections, Limits.floatBytes)
      let mlp = try product(
        patches, Int64(vision.outHiddenSize), Self.projections, Limits.floatBytes)
      let projected = try product(
        imageTokens, Int64(vision.intermediateSize), Self.projections, Limits.floatBytes)
      let embeddings = try product(
        imageTokens, Int64(vision.outHiddenSize), Self.residuals, Limits.floatBytes)
      return try sum(
        product(patchBytes(tokens: tokens), Limits.pair),
        positional,
        embeddings,
        max(sum(qkv, scores), mlp, projected))
    }

    private func weightBudget(_ directory: URL) throws -> WeightBudget {
      var wide = false
      let weights = try safetensorSizes(in: directory) { name, dtype, shape, size in
        guard let shape, dtype == "F32" || dtype == "BF16" || dtype == "F16",
          !shape.isEmpty, shape.allSatisfy({ $0 > 0 })
        else { throw EstimationError.invalid("Check the floating GLM-4.5V tensor \(name).") }
        let width = dtype == "F32" ? Limits.floatBytes : Limits.halfBytes
        guard try shape.reduce(width, { try product($0, Int64($1)) }) == size else {
          throw EstimationError.invalid("Check the GLM-4.5V weight size for \(name).")
        }
        if width == Limits.floatBytes, !name.hasSuffix(".mlp.gate.weight"),
          !name.hasSuffix(".e_score_correction_bias")
        {
          wide = true
        }
      }
      let payload = try weights.values.reduce(0) { try sum($0, $1) }
      var packed: [String: Int64] = [:]
      for (name, bytes) in weights {
        guard let experts = name.range(of: ".mlp.experts."),
          let projection = name[experts.upperBound...].firstIndex(of: ".")
        else { continue }
        let key = String(name[..<experts.lowerBound]) + name[projection...]
        packed[key] = try sum(packed[key] ?? 0, bytes)
      }
      guard payload > 0, !packed.isEmpty else {
        throw EstimationError.invalid("Provide unfused GLM-4.5V weight shards.")
      }
      let stack = try packed.values.reduce(0) { try sum($0, $1) }
      let padding = try sum(
        allocatorPadding(Array(weights.values), pageSize: pageSize),
        allocatorPadding(Array(packed.values), pageSize: pageSize))
      return WeightBudget(
        payload: payload,
        padding: padding,
        elementBytes: wide ? Limits.floatBytes : Limits.halfBytes,
        stack: stack)
    }
  }
}
