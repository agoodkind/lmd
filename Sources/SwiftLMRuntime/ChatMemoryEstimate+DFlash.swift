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
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "DFlashMemoryEstimate")

extension ChatMemoryEstimate.Model {
  struct Drafter: Decodable { let targetLayerIds: [Int64] }

  var isDenseDFlashTarget: Bool {
    ["qwen3_5", "qwen3_5_text", "qwen3_8", "qwen3_8_text"].contains(modelType)
      && (numExperts ?? 0) == 0
  }

  var isSerialDFlashTarget: Bool {
    isDenseDFlashTarget || modelType == "flint" || isMoEDFlashTarget || isFlashNext
      || inklingConfiguration != nil
  }

  var isMoEDFlashTarget: Bool {
    ["qwen3_5_moe", "qwen3_5_moe_text"].contains(modelType)
  }

  func moeDraft(_ data: Data) throws -> Qwen35MoEDraft? {
    let qwen36Layers: Int64 = 40
    let ornithLayers: Int64 = 48
    guard isMoEDFlashTarget,
      numHiddenLayers == qwen36Layers || numHiddenLayers == ornithLayers
    else { return nil }
    return try Qwen35MoEDraft(target: data)
  }

  var hasQwen27BGeometry: Bool {
    let layers: Int64 = 64
    let width: Int64 = 5_120
    let vocabulary: Int64 = 248_320
    return isDenseDFlashTarget && numHiddenLayers == layers && hiddenSize == width
      && vocabSize == vocabulary
  }
}

// MARK: - ChatMemoryEstimate

extension ChatMemoryEstimate {
  static func configuration(_ model: ModelDescriptor) throws -> Data {
    let url = URL(fileURLWithPath: model.path)
    if url.pathExtension.lowercased() == "gguf" {
      return try GGUFModelInfo.inspect(url: url, includeVision: false).configuration
    }
    return try Data(contentsOf: url.appendingPathComponent("config.json"))
  }

  public static func supportsDFlashVision(_ target: ModelDescriptor) throws -> Bool {
    // The catalog checks the tower, processor and tokenizer or the GGUF projector.
    let url = URL(fileURLWithPath: target.path)
    if url.pathExtension.lowercased() == "gguf" {
      let info = try GGUFModelInfo.inspect(url: url, includeVision: false)
      if info.architecture == "qwen35" { return true }
      guard info.architecture == "qwen35moe" else { return false }
      return try Model.read(info.configuration).moeDraft(info.configuration) != nil
    }
    guard try ModelCatalog.hasSafetensors(in: target.path) else { return false }
    let data = try configuration(target)
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let root = try decoder.decode(Discriminator.self, from: data)
    if root.modelType == "inkling2_loop" {
      return try inklingProfile(data).configuration.visionConfiguration != nil
    }
    guard ["qwen3_5", "qwen3_8", "qwen3_5_moe"].contains(root.modelType) else { return false }
    let model = try Model.read(data)
    return try model.isDenseDFlashTarget || model.moeDraft(data) != nil
  }

  struct DFlashVision {
    let image: ImageWorkspace
    let tokens: Int64
    let step: Int64

    // The caller can retain the pixels during generation. The target keeps one rotary delta.
    var retained: Int64 {
      get throws { try sum(image.input, Int64(MemoryLayout<Int32>.stride)) }
    }

    func prefill(text: Int64, capture: Int64, projecting: Int64) throws -> Int64 {
      let axes: Int64 = 3
      let positions = try product(tokens, axes, Int64(MemoryLayout<Int32>.stride))
      // Joining the chunk features creates one extra buffer before the draft projection.
      let join = tokens > step ? capture : 0
      let target = try sum(image.merged, positions, max(text, join))
      let draft = try sum(capture, max(target, projecting))
      return try sum(retained, max(image.vision, draft))
    }
  }

  public static func defaultDFlash2Draft(for target: ModelDescriptor) throws -> String {
    let metadata = try configuration(target)
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let root = try decoder.decode(Discriminator.self, from: metadata)
    if root.modelType == "inkling2_loop" {
      guard try inklingProfile(metadata).matchesMini else {
        throw EstimationError.invalid("Choose an explicit compatible Inkling DFlash2 draft.")
      }
      return Inkling2DraftProfile.draft
    }
    if root.modelType == "flint" {
      guard try flintTarget(metadata).matchesReleasedDraft else {
        throw EstimationError.invalid("Select a compatible Flint DFlash2 draft with --draft-model.")
      }
      return FlintConfiguration.dflash2Draft
    }
    let model = try Model.read(metadata)
    if model.isQwen4 { return "incoai/Qwen4-35B-A3B-DFlash2" }
    if model.isFlashNext {
      let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: metadata)
      guard config.dflash2ContextLength != nil else {
        throw EstimationError.invalid("Select the released Flash-Next text checkpoint for DFlash2.")
      }
      return Qwen4ExpConfiguration.dflash2Draft
    }
    if let family = try model.moeDraft(metadata),
      let draft = family.automaticReference(for: target.slug ?? target.id)
    {
      return draft
    }
    // Qwen3.5 and Qwen3.8 share the same 27B geometry and can share the same model type.
    let declared = ["qwen3_8", "qwen3_8_text"]
    let name = ((target.slug ?? target.id) as NSString).lastPathComponent.lowercased()
    let canonical =
      name == "qwen3.8-27b" || name.hasPrefix("qwen3.8-27b-")
      || name == "qwen3.8-27b.gguf"
    guard model.hasQwen27BGeometry,
      declared.contains(root.modelType) || declared.contains(model.modelType) || canonical
    else {
      throw EstimationError.invalid("Select a compatible DFlash2 draft with --draft-model.")
    }
    return "incoai/Qwen3.8-27B-DFlash2"
  }

  struct DraftSelection {
    let options: ChatLoadOptions?
    let metadata: Data?
    let bytes: Int64
    let nativeText: Bool

    func prepare(
      target: Model, targetMetadata: Data, tokens: Int64, step: Int64, bounded: Bool
    ) throws
      -> (Model?, Costs?)
    {
      let second = options?.speculation == .dflash2
      let scoring = options?.prefillBackend == .specPrefill
      let draft = try metadata.map { data in
        try Model.read(data, dflash: second, options: scoring ? options : nil)
      }
      if options?.speculation == .dflash || (second && target.isSerialDFlashTarget) {
        guard var draft, let metadata, bytes > 0, tokens > 0 else {
          throw EstimationError.invalid("Provide the DFlash draft metadata and weight size.")
        }
        let profile = try serialProfile(target: target, metadata: targetMetadata, second: second)
        let settings = try validateDFlash(
          target: target,
          draft: draft,
          metadata: metadata,
          tokens: tokens,
          second: second,
          profile: profile)
        if second { draft.blockSize = settings.dflashConfig.blockSize }
        let costs = try dflashCosts(
          draft, tokens: tokens, target: target, selector: second ? settings.dflashConfig : nil)
        return (draft, costs)
      }
      let extra =
        try scoring
        ? scoringCosts(target: target, draft: draft, tokens: tokens, step: step)
        : draft?.draftCosts(tokens: tokens, step: step, bounded: bounded, dflash: second)
      return (draft, extra)
    }

    private func serialProfile(target: Model, metadata: Data, second: Bool) throws -> SerialProfile?
    {
      guard second else { return nil }
      let explicitText = nativeText && options?.languageOnly == true && options?.draftModel != nil
      if target.isFlashNext {
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: metadata)
        if explicitText, config.explicitNativeDFlash2ContextLength != nil { return .explicitNative }
        return .qwen(.flashNext)
      }
      if let family = try target.moeDraft(metadata) { return .qwen(.moe(family)) }
      if explicitText, try Qwen35MoEDraft.supportsExplicitNativeTarget(metadata) {
        return .explicitNative
      }
      return nil
    }
  }

  private enum SerialProfile {
    case qwen(QwenDFlash2Profile)
    case explicitNative
  }

  /// Read the target geometry once for the catalog search, including GGUF targets.
  public static func compatibleDFlashDrafts(
    for target: ModelDescriptor, contextLength: Int?, candidates: [ModelDescriptor]
  ) throws -> [ModelDescriptor] {
    let model = try Model.read(configuration(target))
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
        _ = try validateDFlash(
          target: model, draft: draft, metadata: data, tokens: Int64(length), second: false)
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

  struct DraftMetadata: Decodable {
    static let ornithMaskWidth: Int64 = 3_072

    enum MaskSource: String, Decodable { case sidecar }

    struct Features: Decodable {
      let maskTokenId: Int64
      let maskSource: MaskSource?
      let causalHead: JSONValue?
      let blockSize: Int64?
      let convGroupSize: Int64?
      let convKernelSize: Int64?
      let selectorRank: Int64?
      let selectorTopK: Int64?
      let finalLogitSoftcapping: JSONValue?
      let selectorSoftcapMode: String?
      let outputMultiplier: Double?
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

    func validateSliding(target: Model, draft: Model, captures: [Int64], metadata: Data) throws {
      try validateSelector(target: target, captures: captures)
      try target.inklingConfiguration?.validateMiniDraft(metadata)
      let maximum = Int64(Int32.max)
      let kernelWidth: Int64 = 2
      let coefficientCount = kernelWidth * Limits.pair
      let qwen38Mask: Int64 = 248_070
      let features = dflashConfig
      guard isCausal == .bool(false),
        draft.tieWordEmbeddings == nil || draft.tieWordEmbeddings == .bool(false),
        (features.outputMultiplier ?? 1) == 1,
        draft.attentionBias == nil || draft.attentionBias == .bool(false),
        draft.useSlidingWindow == .bool(true), let window = draft.slidingWindow, window > 0,
        let group = features.convGroupSize, group > 0, draft.hiddenSize.isMultiple(of: group),
        features.convKernelSize == kernelWidth, let rank = features.selectorRank, rank > 0,
        let count = features.selectorTopK, count > 0, count <= draft.vocabSize,
        window <= maximum, rank <= maximum, draft.vocabSize <= maximum,
        let limit = draft.maxPositionEmbeddings, limit <= Int32.max,
        let inner = draft.intermediateSize, inner <= maximum,
        draft.numAttentionHeads <= maximum / draft.dimension,
        draft.hiddenSize <= maximum / Int64(captures.count),
        draft.hiddenSize / group <= maximum / coefficientCount,
        !target.hasQwen27BGeometry || features.maskTokenId == qwen38Mask
      else {
        throw EstimationError.invalid("Check the DFlash2 window, convolution, selector and mask.")
      }
      let fields = try JSONDecoder().decode([String: JSONValue].self, from: metadata)
      let keys = [
        "block_size", "conv_group_size", "conv_kernel_size", "selector_rank", "selector_top_k",
        "mask_token_id", "mask_source", "target_layer_ids", "causal_head", "output_multiplier",
        "final_logit_softcapping", "selector_softcap_mode",
      ]
      guard case .object(let nested)? = fields["dflash_config"],
        fields["quantization"] == nil, fields["quantization_config"] == nil,
        fields["text_config"] == nil,
        keys.allSatisfy({ fields[$0] == nil || fields[$0] == .null || fields[$0] == nested[$0] })
      else {
        throw EstimationError.invalid("Remove conflicting DFlash2 settings outside dflash_config.")
      }
    }

    func matches(_ profile: QwenDFlash2Profile, draft: Model, captures: [Int64]) -> Bool {
      profile.matches(
        width: draft.hiddenSize,
        targetLayers: numTargetLayers,
        vocabulary: draft.vocabSize,
        layers: draft.numHiddenLayers,
        intermediate: draft.intermediateSize,
        heads: draft.numAttentionHeads,
        kvHeads: draft.numKeyValueHeads,
        headDim: draft.headDim,
        window: draft.slidingWindow,
        theta: ropeTheta ?? ropeParameters?.ropeTheta,
        block: dflashConfig.blockSize,
        mask: dflashConfig.maskTokenId,
        captures: captures,
        group: dflashConfig.convGroupSize,
        kernel: dflashConfig.convKernelSize,
        rank: dflashConfig.selectorRank,
        topK: dflashConfig.selectorTopK)
    }

    private func validateSelector(target: Model, captures: [Int64]) throws {
      let features = dflashConfig
      guard let inkling = target.inklingConfiguration else {
        guard features.finalLogitSoftcapping == nil,
          features.selectorSoftcapMode != "after_correction"
        else { throw EstimationError.invalid("Unexpected DFlash2 selector cap.") }
        return
      }
      let cap: Float
      switch features.finalLogitSoftcapping {
      case .int(let value): cap = Float(value)
      case .double(let value): cap = Float(value)
      default: throw EstimationError.invalid("Provide the Inkling DFlash2 selector cap.")
      }
      guard features.selectorSoftcapMode == "after_correction",
        let block = features.blockSize, let top = features.selectorTopK,
        inkling.accepts(
          mask: Int(features.maskTokenId),
          captures: captures.map { Int($0) },
          topK: Int(top),
          cap: cap,
          block: Int(block))
      else { throw EstimationError.invalid("Check Inkling DFlash2 visit IDs, mask and score cap.") }
    }

    func validate(second: Bool) throws {
      let expected = second ? "DFlash2DraftModel" : "DFlashDraftModel"
      guard architectures == [expected], modelType == "qwen3", textConfig == nil,
        hiddenAct == nil || hiddenAct == "silu", quantization == nil, quantizationConfig == nil,
        dflashConfig.causalHead == nil || dflashConfig.causalHead == .bool(false),
        isCausal == nil || isCausal == .bool(false)
      else { throw EstimationError.invalid("Select a compatible Qwen3 \(expected) draft.") }
      let theta = ropeTheta ?? ropeParameters?.ropeTheta
      guard let theta, theta.isFinite, theta > 0, rmsNormEps.isFinite, rmsNormEps > 0,
        ropeScaling == nil, (ropeParameters?.ropeType ?? "default") == "default",
        ropeParameters == nil || ropeParameters?.ropeTheta == theta
      else { throw EstimationError.invalid("Check the DFlash rotary and normalization settings.") }
    }
  }

  private static func validateExplicitMaskSidecar(
    _ settings: DraftMetadata, target: Model, second: Bool, profile: SerialProfile?
  ) throws {
    guard settings.dflashConfig.maskSource == .sidecar else { return }
    guard second, case .explicitNative = profile, target.isMoEDFlashTarget,
      target.hiddenSize == DraftMetadata.ornithMaskWidth
    else {
      throw EstimationError.invalid(
        "A declared mask sidecar requires an explicit native MoE target of width 3072.")
    }
  }

  private static func validateDFlash(
    target: Model,
    draft: Model,
    metadata: Data,
    tokens: Int64,
    second: Bool,
    profile: SerialProfile? = nil
  ) throws -> DraftMetadata {
    let visits = target.inklingConfiguration.map { Int64($0.visits) }
    if !second || (profile == nil && target.modelType != "flint" && visits == nil) {
      try validateDFlashTarget(target)
    }
    let layers = visits ?? target.numHiddenLayers
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let settings = try decoder.decode(DraftMetadata.self, from: metadata)
    try settings.validate(second: second)
    try validateExplicitMaskSidecar(settings, target: target, second: second, profile: profile)
    let size = second ? settings.dflashConfig.blockSize : draft.blockSize
    guard let limit = target.maxPositionEmbeddings, let draftLimit = draft.maxPositionEmbeddings,
      tokens <= limit, tokens <= draftLimit, let block = size, block > 1,
      block <= draftLimit, draft.hiddenSize == target.hiddenSize,
      draft.vocabSize == target.vocabSize,
      settings.numTargetLayers == layers,
      (0..<target.vocabSize).contains(settings.dflashConfig.maskTokenId)
    else { throw EstimationError.invalid("Check DFlash target dimensions, mask and context.") }
    guard let captures = draft.dflashConfig?.targetLayerIds, !captures.isEmpty,
      Set(captures).count == captures.count,
      captures.allSatisfy({ $0 >= 0 && ($0 < layers || $0 == visits) })
    else { throw EstimationError.invalid("Check DFlash target layer IDs.") }
    guard let width = draft.headDim, width.isMultiple(of: Limits.pair),
      draft.numKeyValueHeads != nil, draft.intermediateSize != nil,
      let types = draft.layerTypes, types.count == draft.numHiddenLayers,
      types.allSatisfy({ $0 == (second ? "sliding_attention" : "full_attention") })
    else { throw EstimationError.invalid("Check DFlash attention dimensions and layer types.") }
    if second {
      try settings.validateSliding(
        target: target, draft: draft, captures: captures, metadata: metadata)
      if case .qwen(let released) = profile {
        guard settings.matches(released, draft: draft, captures: captures) else {
          throw EstimationError.invalid("Select the matching Qwen DFlash2 draft.")
        }
      } else if target.modelType == "flint" {
        guard let flint = target.flintConfiguration,
          try flint.acceptsDFlash2(
            mask: Int(settings.dflashConfig.maskTokenId),
            layers: captures.map { Int($0) },
            blockSize: Int(block),
            metadata: metadata)
        else { throw EstimationError.invalid("Check the Flint DFlash2 mask and capture layers.") }
      }
    } else if draft.slidingWindow != nil || draft.useSlidingWindow == .bool(true) {
      throw EstimationError.invalid("Use full attention for DFlash.")
    }
    return settings
  }

  private static func dflashCosts(
    _ draft: Model, tokens: Int64, target: Model, selector: DraftMetadata.Features?
  ) throws -> Costs {
    guard let block = draft.blockSize, let inner = draft.intermediateSize else {
      throw EstimationError.invalid("Supply DFlash block and feed-forward dimensions.")
    }
    let targetType = target.dtype ?? target.torchDtype
    let draftType = draft.dtype ?? draft.torchDtype
    let native = try draft.elementBytes()
    let bytes = draftType != nil && draftType == targetType ? native : Limits.floatBytes
    let pair = try draft.keyValuePair(bytes: bytes, bits: Int(bytes * Limits.bitsPerByte))
    // The first projection reads every feature row before trimming the draft cache.
    let retained = min(tokens, draft.slidingWindow ?? tokens)
    let cache = try product(retained, draft.numHiddenLayers, pair)
    let projected = try product(tokens, sum(product(draft.hiddenSize, bytes), pair))
    // Noise rows join the retained context for attention but never enter the persistent cache.
    let columns = try sum(retained, block)
    let scores = try product(Limits.pair, block, columns, draft.numAttentionHeads, bytes)
    let queries = try product(block, draft.numAttentionHeads, draft.dimension, bytes)
    let attention = try sum(scores, queries, product(columns, pair))
    let feedForward = try product(Limits.pair, block, inner, bytes)
    var logits = try product(block - 1, draft.vocabSize, Limits.floatBytes)
    var coefficients: Int64 = 0
    if let selector, let rank = selector.selectorRank, let count = selector.selectorTopK,
      let group = selector.convGroupSize, let kernel = selector.convKernelSize
    {
      let proposals = block - 1
      // argPartition materializes a vocabulary-wide index row before selecting the top candidates.
      let indices = try product(proposals, draft.vocabSize, Int64(MemoryLayout<UInt32>.stride))
      let queryBytes = try product(proposals, rank, Limits.floatBytes)
      let candidates = try product(proposals, count, sum(rank, Limits.pair), Limits.floatBytes)
      logits = try sum(logits, indices, queryBytes, candidates)
      coefficients = try product(block, Limits.pair, kernel, draft.hiddenSize / group, bytes)
    }
    // Swift stores prompt and reply IDs within one context. MLX also keeps the prompt tensor.
    let hostIDs = try product(tokens, Int64(MemoryLayout<Int>.stride))
    let suppressed = try product(draft.vocabSize, Int64(MemoryLayout<Bool>.stride))
    // The staged token can reference the full block of greedy predictions.
    let deviceIDs = try product(
      sum(tokens, block - 1, min(tokens, block)), Int64(MemoryLayout<UInt32>.stride))
    log.debug("dflash.estimated cache_bytes=\(cache, privacy: .public)")
    return try Costs(
      cache: cache,
      prefill: sum(projected, attention, coefficients),
      decode: max(logits, sum(max(attention, feedForward), coefficients)),
      pausedInputs: sum(hostIDs, suppressed, deviceIDs))
  }
}
