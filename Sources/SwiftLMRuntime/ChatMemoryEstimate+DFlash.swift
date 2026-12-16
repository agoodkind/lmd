//
//  ChatMemoryEstimate+DFlash.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLLM
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "DFlashMemoryEstimate")

extension ChatMemoryEstimate {
  struct DraftSelection {
    let options: ChatLoadOptions?
    let metadata: Data?
    let bytes: Int64

    func prepare(target: Model, tokens: Int64, step: Int64, bounded: Bool) throws
      -> (Model?, Costs?)
    {
      let second = options?.speculation == .dflash2
      let scoring = options?.prefillBackend == .specPrefill
      let draft = try metadata.map { data in
        try Model.read(data, dflash: second, options: scoring ? options : nil)
      }
      if options?.speculation == .dflash {
        guard let draft, let metadata, bytes > 0, tokens > 0 else {
          throw EstimationError.invalid("Provide the DFlash draft metadata and weight size.")
        }
        try validateDFlashTarget(target)
        try validateDFlash(target: target, draft: draft, metadata: metadata, tokens: tokens)
        return try (draft, dflashCosts(draft, tokens: tokens, target: target))
      }
      let extra =
        try scoring
        ? scoringCosts(target: target, draft: draft, tokens: tokens, step: step)
        : draft?.draftCosts(tokens: tokens, step: step, bounded: bounded, dflash: second)
      return (draft, extra)
    }
  }

  /// Read the target geometry once for the catalog search, including GGUF targets.
  public static func compatibleDFlashDrafts(
    for target: ModelDescriptor, contextLength: Int?, candidates: [ModelDescriptor]
  ) throws -> [ModelDescriptor] {
    func configuration(_ model: ModelDescriptor) throws -> Data {
      let directory = URL(fileURLWithPath: model.path, isDirectory: true)
      return try Data(contentsOf: directory.appendingPathComponent("config.json"))
    }
    let metadata: Data
    if target.path.lowercased().hasSuffix(".gguf") {
      let url = URL(fileURLWithPath: target.path)
      metadata = try GGUFModelInfo.inspect(url: url, includeVision: false).configuration
    } else {
      metadata = try configuration(target)
    }
    let model = try Model.read(metadata)
    try validateDFlashTarget(model)
    guard let length = contextLength ?? model.maxPositionEmbeddings, length > 0 else {
      throw EstimationError.invalid("Set a positive DFlash context length.")
    }
    var matches: [ModelDescriptor] = []
    for candidate in candidates {
      guard ModelCatalog.hasDFlashWeights(in: candidate.path) else { continue }
      do {
        let data = try configuration(candidate)
        let draft = try Model.read(data)
        try validateDFlash(target: model, draft: draft, metadata: data, tokens: Int64(length))
        _ = try draft.elementBytes()
      } catch {
        let kind = String(describing: type(of: error))
        log.debug(
          "dflash.incompatible model=\(candidate.id, privacy: .public) error=\(kind, privacy: .public)"
        )
        continue
      }
      matches.append(candidate)
    }
    return matches
  }

  private struct DraftMetadata: Decodable {
    struct Features: Decodable {
      let maskTokenId: Int64
      let causalHead: JSONValue?
    }

    struct Rotary: Decodable {
      let ropeTheta: Float
      let ropeType: String?
    }

    let architectures: [String]
    let modelType: String
    let hiddenAct: String?
    let numTargetLayers: Int64
    let dflashConfig: Features
    let ropeTheta: Float?
    let ropeParameters: Rotary?
    let ropeScaling: JSONValue?
    let rmsNormEps: Float
    let isCausal: JSONValue?
    let textConfig: JSONValue?
    let quantization: JSONValue?
    let quantizationConfig: JSONValue?

    func validate() throws {
      guard architectures == ["DFlashDraftModel"], modelType == "qwen3", textConfig == nil,
        hiddenAct == nil || hiddenAct == "silu", quantization == nil, quantizationConfig == nil,
        dflashConfig.causalHead == nil || dflashConfig.causalHead == .bool(false),
        isCausal == nil || isCausal == .bool(false)
      else { throw EstimationError.invalid("Select a full-attention Qwen3 DFlash draft.") }
      let theta = ropeTheta ?? ropeParameters?.ropeTheta
      guard let theta, theta.isFinite, theta > 0, rmsNormEps.isFinite, rmsNormEps > 0,
        ropeScaling == nil, (ropeParameters?.ropeType ?? "default") == "default",
        ropeParameters == nil || ropeParameters?.ropeTheta == theta
      else { throw EstimationError.invalid("Check the DFlash rotary and normalization settings.") }
    }
  }

  private static func validateDFlashTarget(_ target: Model) throws {
    guard ["qwen3_5", "qwen3_5_text"].contains(target.modelType) else {
      throw EstimationError.invalid("DFlash needs a dense Qwen3.5 target and a local draft.")
    }
  }

  private static func validateDFlash(
    target: Model, draft: Model, metadata: Data, tokens: Int64
  ) throws {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let settings = try decoder.decode(DraftMetadata.self, from: metadata)
    try settings.validate()
    guard let limit = target.maxPositionEmbeddings, let draftLimit = draft.maxPositionEmbeddings,
      tokens <= limit, tokens <= draftLimit, let block = draft.blockSize, block > 1,
      block <= draftLimit, draft.hiddenSize == target.hiddenSize,
      draft.vocabSize == target.vocabSize,
      settings.numTargetLayers == target.numHiddenLayers,
      (0..<target.vocabSize).contains(settings.dflashConfig.maskTokenId)
    else { throw EstimationError.invalid("Check DFlash target dimensions, mask and context.") }
    guard let captures = draft.dflashConfig?.targetLayerIds, !captures.isEmpty,
      Set(captures).count == captures.count,
      captures.allSatisfy({ $0 >= 0 && $0 < target.numHiddenLayers })
    else { throw EstimationError.invalid("Check DFlash target layer IDs.") }
    guard let width = draft.headDim, width.isMultiple(of: Limits.pair),
      draft.numKeyValueHeads != nil, draft.intermediateSize != nil,
      draft.slidingWindow == nil, draft.useSlidingWindow != .bool(true),
      let types = draft.layerTypes, types.count == draft.numHiddenLayers,
      types.allSatisfy({ $0 == "full_attention" })
    else { throw EstimationError.invalid("Check DFlash attention dimensions and layer types.") }
  }

  private static func dflashCosts(_ draft: Model, tokens: Int64, target: Model) throws -> Costs {
    guard let block = draft.blockSize, let inner = draft.intermediateSize else {
      throw EstimationError.invalid("Supply DFlash block and feed-forward dimensions.")
    }
    let targetType = target.dtype ?? target.torchDtype
    let draftType = draft.dtype ?? draft.torchDtype
    let native = try draft.elementBytes()
    let bytes = draftType != nil && draftType == targetType ? native : Limits.floatBytes
    let pair = try draft.keyValuePair(bytes: bytes, bits: Int(bytes * Limits.bitsPerByte))
    // Each full-attention layer retains every committed key and value.
    let cache = try product(tokens, draft.numHiddenLayers, pair)
    let projected = try product(tokens, sum(product(draft.hiddenSize, bytes), pair))
    // Noise rows join the retained context for attention but never enter the persistent cache.
    let columns = try sum(tokens, block)
    let scores = try product(Limits.pair, block, columns, draft.numAttentionHeads, bytes)
    let queries = try product(block, draft.numAttentionHeads, draft.dimension, bytes)
    let attention = try sum(scores, queries, product(columns, pair))
    let feedForward = try product(Limits.pair, block, inner, bytes)
    let logits = try product(block - 1, draft.vocabSize, Limits.floatBytes)
    // Swift stores prompt and reply IDs within one context. MLX also keeps the prompt tensor.
    let hostIDs = try product(tokens, Int64(MemoryLayout<Int>.stride))
    let suppressed = try product(draft.vocabSize, Int64(MemoryLayout<Bool>.stride))
    // The staged token can reference the full block of greedy predictions.
    let deviceIDs = try product(
      sum(tokens, block - 1, min(tokens, block)), Int64(MemoryLayout<UInt32>.stride))
    log.debug("dflash.estimated cache_bytes=\(cache, privacy: .public)")
    return try Costs(
      cache: cache,
      prefill: sum(projected, attention),
      decode: max(logits, attention, feedForward),
      pausedInputs: sum(hostIDs, suppressed, deviceIDs))
  }
}
