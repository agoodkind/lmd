//
//  ChatMemoryEstimate+Metadata.swift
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

private let log = AppLogger.logger(category: "ChatMemoryMetadata")

extension ChatMemoryEstimate {
  static func validateDFlashTarget(_ target: Model) throws {
    guard target.isDenseDFlashTarget else {
      throw EstimationError.invalid("DFlash needs a dense Qwen3.5 target and a local draft.")
    }
  }

  struct Discriminator: Decodable {
    let modelType: String
  }

  struct Envelope: Decodable {
    let architectures: [String]?
    let textConfig: Model?
    let visionConfig: [String: JSONValue]?
  }
}

// MARK: - ChatMemoryEstimate.Model

extension ChatMemoryEstimate.Model {
  private typealias EstimationError = ChatMemoryEstimate.EstimationError
  private typealias Limits = ChatMemoryEstimate.Limits

  static let qwen35 = [
    "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
    "qwen3_8", "qwen3_8_text", "qwen3_8_moe", "qwen3_8_moe_text",
  ]

  var isQwen4: Bool { modelType == "qwen4_moe" || modelType == "qwen4_moe_text" }
  var isFlashNext: Bool { modelType == "qwen4_exp_text" }
  var hasIndexer: Bool { isQwen4 || isFlashNext }
  var isQwen35: Bool { Self.qwen35.contains(modelType) }
  var isQwen3Next: Bool { modelType == "qwen3_next" }
  var usesQwenGatedDelta: Bool { isQwen35 || isQwen3Next }
  var unknownPrecision: Bool { dtype == nil && torchDtype == nil }

  func precision(
    requested: Int?, bounded: Bool, dflash: Bool, gguf: ChatMemoryEstimate.GGUFWorkspace?
  ) throws -> Int {
    if dflash, !isQwen4, !isSerialDFlashTarget {
      throw EstimationError.unsupported("Select a compatible Qwen, Flint or Inkling target.")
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

  var heads: Int64 { numKeyValueHeads ?? numAttentionHeads }
  var dimension: Int64 {
    if modelType == "qwen2" { return hiddenSize / numAttentionHeads }
    return headDim ?? hiddenSize / numAttentionHeads
  }

  func elementBytes(gguf: ChatMemoryEstimate.GGUFWorkspace? = nil) throws -> Int64 {
    switch dtype ?? torchDtype {
    case nil: gguf?.float32Attention == true ? Limits.floatBytes : Limits.halfBytes
    case "float16", "bfloat16", "half": Limits.halfBytes
    case "float32": Limits.floatBytes
    default: throw EstimationError.unsupported("Unknown activation data type.")
    }
  }

  static func read(
    _ data: Data, dflash: Bool = false, options: ChatLoadOptions? = nil
  ) throws -> Self {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    var isQwen35Root = false
    do {
      let root = try decoder.decode(ChatMemoryEstimate.Discriminator.self, from: data)
      if !dflash, let options, options.speculation == .dflash2,
        let target = try serialTarget(
          root.modelType, data: data, options: options, decoder: decoder)
      {
        return target
      }
      if options?.turboKV == true || options?.kvBits != nil,
        ["qwen4_moe", "qwen4_moe_text", "qwen4exp", "qwen4_exp"].contains(root.modelType)
      {
        throw EstimationError.invalid("Disable cache compression for Qwen4 indexer history.")
      }
      isQwen35Root = qwen35.contains(root.modelType)
      let supported =
        ["llama", "qwen2", "qwen3", "qwen3_next", "qwen4_moe", "qwen4_moe_text"] + qwen35
      try validateFamily(root.modelType, options: options)
      let flashNext = root.modelType == "qwen4_exp"
      guard flashNext || supported.contains(root.modelType) else {
        throw EstimationError.unsupported(root.modelType)
      }
      let envelope = try decoder.decode(ChatMemoryEstimate.Envelope.self, from: data)
      if dflash, envelope.architectures?.contains("DFlash2DraftModel") != true {
        throw EstimationError.unsupported("Expected a DFlash2DraftModel draft checkpoint.")
      }
      let model = try envelope.textConfig ?? decoder.decode(Self.self, from: data)
      let next = root.modelType == "qwen3_next"
      guard flashNext == model.isFlashNext, flashNext || supported.contains(model.modelType),
        next == model.isQwen3Next, !next || envelope.textConfig == nil,
        !dflash || (!model.usesQwenGatedDelta && !flashNext)
      else {
        throw EstimationError.unsupported(model.modelType)
      }
      if options?.prefillBackend == .specPrefill {
        try model.validateSpecPrefill(root: root.modelType, nested: envelope.textConfig != nil)
      }
      try model.validate()
      if flashNext { try model.validateFlashNext(data, options: options) }
      try model.validateCache(options, envelope: envelope)
      if dflash, model.dflashConfig == nil {
        throw EstimationError.invalid("DFlash2 requires dflash_config.")
      }
      log.debug("metadata.decoded model=\(model.modelType, privacy: .public)")
      return model
    } catch DecodingError.keyNotFound where isQwen35Root {
      throw EstimationError.unsupported("Incomplete Qwen3.5 text dimensions.")
    } catch let error as DecodingError {
      throw EstimationError.invalid("Cannot decode model metadata. \(error)")
    }
  }

  private static func serialTarget(
    _ type: String, data: Data, options: ChatLoadOptions, decoder: JSONDecoder
  ) throws -> Self? {
    switch type {
    case "inkling2_loop":
      return try readInklingDraftTarget(data, options: options, decoder: decoder)
    case "flint":
      var target = try decoder.decode(Self.self, from: data)
      target.flintConfiguration = try ChatMemoryEstimate.flintTarget(data)
      try target.validateFlintDraftOptions(options)
      return target
    default:
      return nil
    }
  }

  private func validateFlashNext(_ data: Data, options: ChatLoadOptions?) throws {
    // The native decoder expands an absent schedule and multiplies the n-gram head counts.
    guard let layerTypes, layerTypes.count == numHiddenLayers, let ngramSize, ngramSize > 1,
      let headsPerNgram, headsPerNgram > 0, (ngramSize - 1) <= Int64.max / headsPerNgram
    else { throw EstimationError.invalid("Check the Flash-Next layer and n-gram settings.") }
    let config: Qwen4ExpConfiguration
    do {
      config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
      try config.validateModelConfiguration()
    } catch {
      throw EstimationError.invalid("Check the Flash-Next text configuration. \(error)")
    }
    if let options, options.usesDFlash {
      let explicitText =
        options.languageOnly && options.draftModel != nil
        && config.explicitNativeDFlash2ContextLength != nil
      guard options.speculation == .dflash2, config.dflash2ContextLength != nil || explicitText,
        (options.parallel ?? 1) == 1, !options.preemption, !options.streamExperts,
        !options.usesVisionDFlash, options.cluster == nil,
        options.prefillBackend == nil || options.prefillBackend == .mlx
      else {
        throw EstimationError.invalid(
          "Use a compatible Flash-Next text model with one native MLX slot for DFlash2.")
      }
    }
  }

  private func validateSpecPrefill(root: String, nested: Bool) throws {
    if ["qwen2", "qwen3", "llama"].contains(root), !nested { return }
    guard Self.qwen35.contains(root), !root.hasSuffix("_moe_text"),
      !nested || !root.hasSuffix("_text"),
      isQwen35, root.hasPrefix("qwen3_5") == modelType.hasPrefix("qwen3_5")
    else {
      throw EstimationError.invalid("Check the SpecPrefill checkpoint and text model types.")
    }
  }

  func recurrentLayers() throws -> Int64 {
    if isQwen3Next {
      let interval = fullAttentionInterval ?? Limits.fullAttentionInterval
      guard interval > 0, interval <= numHiddenLayers else {
        throw EstimationError.invalid("Use a Qwen3-Next attention interval within its layer count.")
      }
      return numHiddenLayers - numHiddenLayers / interval
    }
    if let layerTypes {
      let allowed =
        ["linear_attention", "full_attention"] + (isQwen4 ? ["indexed_attention"] : [])
      guard layerTypes.count == numHiddenLayers, layerTypes.allSatisfy(allowed.contains) else {
        throw EstimationError.invalid("Invalid hybrid layer schedule.")
      }
      return Int64(layerTypes.count { $0 == "linear_attention" })
    }
    let interval = fullAttentionInterval ?? ChatMemoryEstimate.Limits.fullAttentionInterval
    guard isQwen35, interval > 0 else {
      throw EstimationError.invalid(
        "Supply layer_types or a positive Qwen3.5 attention interval.")
    }
    return numHiddenLayers - numHiddenLayers / interval
  }

  func feedForwardWidth() throws -> Int64 {
    let hybridExperts =
      usesQwenGatedDelta && (modelType.contains("_moe") || (numExperts ?? 0) > 0)
    guard isFlashNext || hybridExperts else {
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
    let selected = try ChatMemoryEstimate.product(numExpertsPerTok, moeIntermediateSize)
    if isQwen3Next {
      return try ChatMemoryEstimate.sum(numExperts, sharedExpertIntermediateSize, selected)
    }
    return max(numExperts, sharedExpertIntermediateSize, selected)
  }

  func cacheBits(
    _ options: ChatLoadOptions?,
    request: Int?,
    bounded: Bool,
    gguf: ChatMemoryEstimate.GGUFWorkspace?
  ) throws -> Int {
    let draft = options?.speculation == .dflash2
    if let options, options.usesVisionDFlash {
      guard request == nil, isSerialDFlashTarget, options.supportsVisionDFlash,
        options.draftModel != nil
      else {
        throw EstimationError.invalid(
          "Use a compatible vision target, a DFlash draft and one native MLX slot.")
      }
    } else if draft, isSerialDFlashTarget, let options {
      guard request == nil, options.kvBits == nil, !options.turboKV, options.kvFormat == nil,
        options.stateFormat != .bf16, options.recurrentSnapshot == nil,
        options.promptCacheEntries == nil, (options.promptCacheDiskMB ?? 0) == 0,
        options.activeKVDiskMB == nil
      else {
        let family =
          switch modelType {
          case "flint": "Flint"
          case "inkling2_loop_text": "Inkling"
          default: "serial"
          }
        throw EstimationError.invalid(
          "Use \(family) DFlash2 with native caches and without prompt snapshots.")
      }
    }
    if options?.activeKVDiskMB != nil {
      let bytes = try activeElementBytes(gguf: gguf)
      return Int(bytes * ChatMemoryEstimate.Limits.bitsPerByte)
    }
    if let format = options?.kvFormat {
      guard request == nil else {
        throw EstimationError.invalid("Omit kv_bits when the model uses kv_format.")
      }
      switch format {
      case .bf16:
        return Int(ChatMemoryEstimate.Limits.halfBytes * ChatMemoryEstimate.Limits.bitsPerByte)
      case .int8: return ChatMemoryEstimate.Limits.eightBits
      case .nvfp4: return ChatMemoryEstimate.Limits.fourBits
      }
    }
    // A request can override a four-bit default with eight-bit affine storage.
    let requested = request ?? options?.kvBits.map { _ in ChatMemoryEstimate.Limits.eightBits }
    return try precision(requested: requested, bounded: bounded, dflash: draft, gguf: gguf)
  }

  func loadWindow(_ options: ChatLoadOptions?) -> Int? {
    guard let options else { return nil }
    if (options.usesDFlash && isSerialDFlashTarget) || options.prefillBackend == .specPrefill
      || options.kvBits != nil || options.kvFormat != nil
      || options.stateFormat != nil || options.recurrentSnapshot != nil
      || options.activeKVDiskMB != nil
    {
      return maxPositionEmbeddings
    }
    return nil
  }

  private static func validateFamily(_ family: String, options: ChatLoadOptions?) throws {
    guard let options else { return }
    let indexed = ["qwen4_moe", "qwen4_moe_text"].contains(family)
    let next = family == "qwen3_next"
    if options.kvFormat != nil, !indexed, !qwen35.contains(family),
      !["qwen2", "qwen3"].contains(family), !(next && options.kvFormat == .bf16)
    {
      throw EstimationError.invalid("Select a supported Qwen text model for kv_format.")
    }
    if options.kvFormat == .nvfp4, !indexed {
      throw EstimationError.invalid("NVFP4 requires Qwen4 MoE attention.")
    }
    if options.recurrentSnapshot == .int8 || options.stateFormat == .bf16,
      !indexed, !qwen35.contains(family), !(next && options.recurrentSnapshot != .int8)
    {
      throw EstimationError.invalid("Select a supported Qwen model with recurrent state.")
    }
  }

  private func validateCache(
    _ options: ChatLoadOptions?, envelope: ChatMemoryEstimate.Envelope
  ) throws {
    guard let options else { return }
    let recurrent = options.recurrentSnapshot == .int8 || options.stateFormat == .bf16
    guard recurrent || options.kvFormat != nil || options.kvBits != nil else { return }
    let textOnly = options.languageOnly || options.streamExperts || options.speculation == .dflash2
    if envelope.visionConfig != nil, !textOnly,
      options.kvFormat != nil || (recurrent && (options.promptCacheDiskMB ?? 0) > 0)
    {
      throw EstimationError.invalid("Select language_only for this cache on a vision model.")
    }
    let layout = try cacheLayout(bytes: elementBytes())
    if recurrent, layout.fixed == 0 {
      throw EstimationError.invalid("Select a checkpoint with recurrent layers.")
    }
    if let format = options.kvFormat {
      guard layout.attention > 0, !slidingAttention,
        options.kvBits == nil, !options.turboKV
      else { throw EstimationError.invalid("Select one cache format with full attention.") }
      if format == .nvfp4, !isQwen4 || !dimension.isMultiple(of: ChatMemoryEstimate.Limits.nvGroup)
      {
        throw EstimationError.invalid("Use Qwen4 MoE attention with 16-element groups.")
      }
      return
    }
    if options.kvBits != nil {
      try validateAffine(options, envelope: envelope, layout: layout)
    }
  }

  private func validateAffine(
    _ options: ChatLoadOptions,
    envelope: ChatMemoryEstimate.Envelope,
    layout: ChatMemoryEstimate.Layout
  ) throws {
    guard envelope.visionConfig == nil || options.languageOnly else {
      throw EstimationError.invalid("Use language_only for affine text caches on vision models.")
    }
    guard layout.attention > 0, dimension.isMultiple(of: ChatMemoryEstimate.Limits.smallGroup)
    else {
      throw EstimationError.invalid("Affine compression requires 32-element attention groups.")
    }
    if (options.promptCacheDiskMB ?? 0) > 0, layout.fixed > 0 {
      throw EstimationError.invalid("Affine disk caching requires only attention layers.")
    }
  }

  private func validate() throws {
    if isQwen35, numKeyValueHeads == nil {
      throw EstimationError.unsupported("Missing Qwen3.5 KV head count.")
    }
    if isQwen3Next, numKeyValueHeads == nil {
      throw EstimationError.invalid("Specify the Qwen3-Next key-value head count.")
    }
    guard numAttentionHeads > 0, heads > 0 else {
      throw EstimationError.invalid("Attention and KV head counts must be positive.")
    }
    guard hiddenSize > 0, numHiddenLayers > 0, vocabSize > 0, dimension > 0,
      numAttentionHeads.isMultiple(of: heads), (intermediateSize ?? 1) > 0,
      (hcCount ?? 1) > 0, headDim != nil || hiddenSize.isMultiple(of: numAttentionHeads)
    else {
      throw EstimationError.invalid(
        "Check the layer count, attention heads and model dimensions.")
    }
  }
}

// MARK: - ChatMemoryEstimate.Costs

extension ChatMemoryEstimate.Costs {
  private typealias Estimate = ChatMemoryEstimate

  mutating func reserveCoreMLSplit(
    options: ChatLoadOptions?, model: ChatMemoryEstimate.Model, checkpointBytes: Int64
  ) throws {
    guard options?.prefillBackend == .coreMLSplit else { return }
    let prefix: Int64 = 256
    let minimumLayers: Int64 = 2
    guard model.modelType == "qwen2", model.quantization == nil,
      model.numHiddenLayers >= minimumLayers,
      model.maxPositionEmbeddings.map({ Int64($0) > prefix }) ?? true
    else {
      throw Estimate.EstimationError.invalid(
        "Use floating-point Qwen2 weights for split Core ML prefill.")
    }
    let scoreBuffers: Int64 = 4
    let activationCopies: Int64 = 8
    let scalar = Estimate.Limits.floatBytes
    let pair = Estimate.Limits.pair
    // Core ML can retain an unpacked CPU copy and a device copy of the compiled weights.
    let resident = try Estimate.product(pair, checkpointBytes)
    let caches = try Estimate.product(
      prefix, model.numHiddenLayers, model.heads, model.dimension, pair, scalar)
    let scores = try Estimate.product(
      scoreBuffers, model.numHiddenLayers, model.numAttentionHeads, prefix, prefix, scalar)
    let hidden = try Estimate.sum(model.hiddenSize, model.intermediateSize ?? 0)
    let activations = try Estimate.product(
      activationCopies, model.numHiddenLayers, prefix, hidden, scalar)
    let splitPrefill = try Estimate.sum(prefill, resident, caches, scores, activations)
    let splitDecode = try Estimate.sum(decode, resident)
    prefill = splitPrefill
    decode = splitDecode
  }
}
