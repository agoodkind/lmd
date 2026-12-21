//
//  ChatMemoryEstimate+MTP.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLLM
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "MTPMemoryEstimate")

extension ChatMemoryEstimate {
  public static func supportsNativeMTPSnapshots(
    for target: ModelDescriptor, streamExperts: Bool = false
  ) throws -> Bool {
    try Task.checkCancellation()
    let directory = URL(fileURLWithPath: target.path, isDirectory: true)
    guard directory.pathExtension.lowercased() != "gguf" else { return false }
    let data = try configuration(target)
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let metadata = try decoder.decode(MTPSelection.Metadata.self, from: data)
    let moe = metadata.modelType == "qwen3_5_moe"
    guard !streamExperts || moe else { return false }
    guard
      moe || metadata.modelType == "qwen3_5"
        || (metadata.modelType == "qwen3_5_text" && metadata.textConfig == nil)
    else { return false }
    let text = try MTPSelection.qwenText(data, metadata: metadata)
    if moe {
      guard text.numExperts > 0, text.numExpertsPerTok > 0,
        text.numExpertsPerTok <= text.numExperts
      else { return false }
    }
    guard text.mtpNumHiddenLayers == 1, !text.resolvedLayerTypes.isEmpty,
      text.resolvedLayerTypes.allSatisfy({ $0 == "full_attention" }),
      hasLocalMTPTokenizer(in: directory)
    else { return false }
    let sizes = try safetensorSizes(in: directory)
    return ["mtp.", "language_model.mtp."].contains { prefix in
      let layer = prefix + "layers.0."
      return (sizes[prefix + "fc.weight"] ?? 0) > 0
        && sizes.contains { $0.key.hasPrefix(layer) && $0.value > 0 }
    }
  }

  private static func hasLocalMTPTokenizer(in directory: URL) -> Bool {
    let files = FileManager.default
    let tokenizer = "tokenizer.json"
    let selected =
      files.fileExists(atPath: directory.appendingPathComponent(tokenizer).path)
      ? directory : directory.appendingPathComponent("tokenizer-compat")
    return [tokenizer, "tokenizer_config.json"].allSatisfy { name in
      files.isReadableFile(atPath: selected.appendingPathComponent(name).path)
    }
  }

  static func estimate(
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
    vision: Bool = false,
    float32Weights: Bool = false
  ) throws -> ChatMemoryEstimate {
    if let draftMetadata, convertedText(draftMetadata)?.usesIndexedText == true {
      throw EstimationError.invalid("Use the indexed text model without speculative decoding.")
    }
    if let model = try indexedText(metadata, floatWeights: float32Weights) {
      guard gguf == nil, !vision, draftMetadata == nil, draftBytes == 0, kvBits == nil else {
        throw EstimationError.invalid("Use the converted text decoder with native indexed caches.")
      }
      return try estimateIndexedText(
        model,
        modelBytes: modelBytes,
        context: contextLength ?? activeTokens,
        options: options,
        padding: allocatorPaddingBytes)
    }
    if options?.prefillBackend == .specPrefill,
      draftBytes <= 0 || kvBits != nil || gguf != nil || options?.speculation != nil
    {
      throw EstimationError.invalid("SpecPrefill requires a separate MLX scoring model.")
    }
    if options?.speculation == .dflash,
      options?.draftModel == nil || modelBytes <= 0 || kvBits != nil
    {
      throw EstimationError.invalid("Select an explicit DFlash draft and native target cache.")
    }
    guard options?.streamExperts != true else {
      throw EstimationError.invalid("Inspect expert tensors before estimating streamed weights.")
    }
    guard let options, options.speculation == .mtp else {
      return try estimateOrdinary(
        metadata: metadata,
        modelBytes: modelBytes,
        contextLength: contextLength,
        gguf: gguf,
        options: options,
        draftBytes: draftBytes,
        draftMetadata: draftMetadata,
        kvBits: kvBits,
        activeTokens: activeTokens,
        allocatorPaddingBytes: allocatorPaddingBytes,
        vision: vision,
        float32Weights: float32Weights)
    }

    let external = options.draftModel != nil
    guard modelBytes > 0, (allocatorPaddingBytes ?? 0) >= 0, (options.parallel ?? 1) > 0,
      (options.prefillSize ?? 1) > 0, external == (draftMetadata != nil),
      external ? draftBytes > 0 && gguf == nil : draftBytes == 0
    else {
      throw EstimationError.invalid("Check MTP checkpoint sizes, metadata and slot counts.")
    }
    let selection = MTPSelection(
      options: options,
      context: contextLength ?? activeTokens,
      weights: modelBytes,
      assistant: draftBytes,
      padding: allocatorPaddingBytes,
      gguf: gguf)
    return try selection.estimate(target: metadata, draft: draftMetadata)
  }

  private struct TextEnvelope<T: Decodable>: Decodable {
    let text: T

    enum CodingKeys: String, CodingKey { case text = "text_config" }
  }

  struct MTPSelection {
    let options: ChatLoadOptions
    let context: Int?
    let weights: Int64
    let assistant: Int64
    let padding: Int64?
    let gguf: GGUFWorkspace?

    var slots: Int64 { Int64(options.parallel ?? 1) }

    struct Text: Decodable {
      let dtype: String?
      let torchDtype: String?
      let maxPositionEmbeddings: Int?
    }

    struct Metadata: Decodable {
      let modelType: String
      let textConfig: Text?
      let dtype: String?
      let torchDtype: String?

      var precision: String? {
        textConfig?.dtype ?? textConfig?.torchDtype ?? dtype ?? torchDtype
      }

      func bytes() throws -> Int64 {
        switch precision {
        case "bfloat16", "float16", "half": return Limits.halfBytes
        case "float32", nil: return Limits.floatBytes
        default: throw EstimationError.unsupported("Unknown MTP activation precision.")
        }
      }
    }

    func estimate(target: Data, draft: Data?) throws -> ChatMemoryEstimate {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let descriptor = try decoder.decode(Metadata.self, from: target)
      let drafter = try draft.map { try decoder.decode(Metadata.self, from: $0) }
      if descriptor.modelType == "gemma4" || descriptor.modelType == "gemma4_unified" {
        guard let draft, let drafter, !options.languageOnly,
          drafter.modelType == descriptor.modelType + "_assistant"
        else {
          throw EstimationError.invalid(
            "Gemma MTP requires a matching assistant and vision target.")
        }
        let text = try JSONDecoder().decode(
          TextEnvelope<MLXVLM.Gemma4TextConfiguration>.self, from: target
        ).text
        let prediction = try JSONDecoder().decode(Gemma4AssistantConfiguration.self, from: draft)
        return try gemma(
          text: text, prediction: prediction, bytes: descriptor.bytes(), headBytes: drafter.bytes())
      }
      let type = descriptor.modelType
      guard Qwen35MTPDraftModel.modelTypes.contains(type), !type.hasSuffix("_mtp") else {
        throw EstimationError.unsupported("MTP does not support the target \(type).")
      }
      if let drafter {
        guard Qwen35MTPDraftModel.modelTypes.contains(drafter.modelType),
          drafter.modelType.prefix("qwen3_5".count) == type.prefix("qwen3_5".count)
        else { throw EstimationError.invalid("Choose an MTP head for the same Qwen family.") }
      }
      return try qwen(target: target, descriptor: descriptor, draft: draft, drafter: drafter)
    }

    static func qwenText(_ data: Data, metadata: Metadata) throws -> Qwen35TextConfiguration {
      let decoder = JSONDecoder()
      if metadata.textConfig != nil {
        return try decoder.decode(TextEnvelope<Qwen35TextConfiguration>.self, from: data).text
      }
      return try decoder.decode(Qwen35TextConfiguration.self, from: data)
    }

    private func predictionLayer(
      target: Data, descriptor: Metadata, draft: Data?, drafter: Metadata?
    ) throws -> Qwen35TextConfiguration {
      let targetText = try Self.qwenText(target, metadata: descriptor)
      let prediction: Qwen35TextConfiguration
      if let draft, let drafter {
        prediction = try Self.qwenText(draft, metadata: drafter)
      } else {
        guard targetText.mtpNumHiddenLayers > 0 else {
          throw EstimationError.invalid("Choose a Qwen checkpoint with a prediction head.")
        }
        prediction = targetText
      }
      guard targetText.hiddenSize == prediction.hiddenSize,
        targetText.vocabularySize == prediction.vocabularySize,
        prediction.kvHeads > 0, prediction.attentionHeads > 0,
        prediction.mtpNumHiddenLayers >= 0
      else { throw EstimationError.invalid("Incompatible Qwen MTP dimensions.") }
      return prediction
    }

    private func qwen(target: Data, descriptor: Metadata, draft: Data?, drafter: Metadata?)
      throws -> ChatMemoryEstimate
    {
      if options.turboKV || options.kvFormat != nil,
        !options.supportsEmbeddedTextMTP || gguf != nil
      {
        throw EstimationError.invalid("Use compressed attention with one embedded Qwen text head.")
      }
      let prediction = try predictionLayer(
        target: target, descriptor: descriptor, draft: draft, drafter: drafter)
      let limit = try contextLimit(target, descriptor)
      // Apply the vision workspace once after combining target and prediction head prefill.
      var textWorkspace = gguf
      textWorkspace?.image = nil
      // The shared MTP iterator captures one target hidden row for each prompt token.
      let base = try estimateOrdinary(
        metadata: target,
        modelBytes: weights,
        contextLength: limit,
        gguf: textWorkspace,
        options: ChatLoadOptions(
          languageOnly: options.languageOnly,
          speculation: .mtp,
          streamExperts: options.streamExperts,
          kvFormat: options.kvFormat,
          stateFormat: options.stateFormat,
          prefillSize: limit,
          parallel: options.parallel),
        allocatorPaddingBytes: padding,
        promptCaching: false)
      let headBytes = try drafter?.bytes() ?? descriptor.bytes()
      let tokens = Int64(limit)
      let width = prediction.headDim ?? prediction.hiddenSize / prediction.attentionHeads
      guard width > 0 else { throw EstimationError.invalid("Invalid MTP attention head size.") }
      let layers = Int64(max(1, prediction.mtpNumHiddenLayers))
      let pair = try product(Limits.pair, Int64(prediction.kvHeads), Int64(width), headBytes)
      // NextN allocates an independent KVCacheSimple for each full-attention layer.
      let rows = try sum(tokens, Limits.cacheStep - 1) / Limits.cacheStep
      let cache = try product(slots, rows, Limits.cacheStep, pair, layers)
      let row = try product(
        Int64(prediction.hiddenSize), max(headBytes, Int64(base.kvBits) / Limits.bitsPerByte))
      let captured = try product(tokens, slots, row)
      let shifted = try product(tokens, slots, sum(product(Limits.pair, row), pair))
      var prefill = try sum(captured, max(base.prefillBytes, shifted))
      if options.usesVisionMTP {
        let image = try gguf?.image ?? qwenImageWorkspace(metadata: target, tokens: tokens)
        prefill = try product(slots, image.prefillBytes(text: prefill / slots))
      }
      // Conversion can retain the native target while it packs the attention history.
      let conversion = options.turboKV ? base.cacheBytes : 0
      prefill = try sum(prefill, conversion)
      let decode = try sum(product(Limits.pair, base.decodeBytes), product(slots, row), conversion)
      let buffers = Reservation(
        target: base.cacheBytes, draft: cache, prefill: prefill, decode: decode)
      return try result(
        tokens: limit,
        bits: base.kvBits,
        buffers: buffers,
        lowerBound: base.isLowerBound || (drafter != nil && drafter?.precision == nil))
    }

    private func contextLimit(_ data: Data, _ descriptor: Metadata) throws -> Int {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let text = try descriptor.textConfig ?? decoder.decode(Text.self, from: data)
      guard let count = context ?? text.maxPositionEmbeddings, count > 0 else {
        throw EstimationError.invalid("Specify a positive context length for MTP.")
      }
      return count
    }

    private func gemma(
      text: MLXVLM.Gemma4TextConfiguration,
      prediction: Gemma4AssistantConfiguration,
      bytes: Int64,
      headBytes: Int64
    ) throws -> ChatMemoryEstimate {
      let draft = prediction.textConfiguration
      guard text.hiddenSize > 0, text.hiddenSize == prediction.backboneHiddenSize,
        text.vocabularySize > 0, text.vocabularySize == draft.vocabularySize,
        text.hiddenLayers > 0, text.layerTypes.count == text.hiddenLayers,
        text.numKVSharedLayers >= 0, text.numKVSharedLayers < text.hiddenLayers,
        draft.hiddenSize > 0, draft.hiddenLayers > 0, draft.layerTypes.count == draft.hiddenLayers,
        draft.slidingWindow >= text.slidingWindow, text.slidingWindow > 0
      else { throw EstimationError.invalid("Gemma target and assistant dimensions do not match.") }
      let length = context ?? text.maxPositionEmbeddings
      guard length > 0 else { throw EstimationError.invalid("Specify a positive context length.") }
      let tokens = Int64(length)
      let cache = try gemmaCache(text, draft: draft, tokens: tokens, bytes: bytes)
      let hidden = try product(bytes, Int64(text.hiddenSize))
      let vocab = try product(Int64(text.vocabularySize), Limits.floatBytes)
      let projections = try product(
        Int64(text.attentionHeads), Int64(max(text.headDim, text.globalHeadDim)), bytes)
      let feedForward = try product(Int64(text.intermediateSize), Limits.pair, bytes)
      let work = try sum(hidden, max(vocab, projections, feedForward))
      let prefill = try product(
        slots, min(tokens, Int64(options.prefillSize ?? Limits.defaultPrefill)), work)
      let draftWork = try sum(
        product(Limits.pair, hidden),
        product(Int64(max(draft.hiddenSize, draft.intermediateSize)), headBytes),
        vocab)
      // SwiftLM requests three Gemma proposals and verifies them with a bonus token.
      let verificationWidth: Int64 = 4
      let decode = try product(slots, sum(draftWork, product(work, verificationWidth)))
      // The assistant reads the target's K/V pairs. Vision activations depend on the request.
      let buffers = try Reservation(
        target: product(slots, cache), draft: 0, prefill: prefill, decode: decode)
      return try result(
        tokens: length, bits: Int(bytes * Limits.bitsPerByte), buffers: buffers, lowerBound: true)
    }

    private func gemmaCache(
      _ text: MLXVLM.Gemma4TextConfiguration,
      draft: MLXVLM.Gemma4TextConfiguration,
      tokens: Int64,
      bytes: Int64
    ) throws -> Int64 {
      let layers = text.layerTypes.prefix(text.hiddenLayers - text.numKVSharedLayers)
      let full = "full_attention"
      let sliding = "sliding_attention"
      guard layers.contains(full), layers.contains(sliding),
        text.layerTypes.allSatisfy({ $0 == full || $0 == sliding }),
        draft.layerTypes.allSatisfy({ $0 == full || $0 == sliding }),
        text.attentionHeads > 0, draft.attentionHeads > 0
      else { throw EstimationError.invalid("Gemma MTP requires full and sliding attention.") }
      var cache: Int64 = 0
      for type in [full, sliding] {
        let global = type == full
        let heads = global && text.attentionKEqV ? text.globalKVHeads ?? text.kvHeads : text.kvHeads
        let dimension = global && text.globalHeadDim > 0 ? text.globalHeadDim : text.headDim
        let shared =
          global && draft.attentionKEqV ? draft.globalKVHeads ?? draft.kvHeads : draft.kvHeads
        let width = global && draft.globalHeadDim > 0 ? draft.globalHeadDim : draft.headDim
        guard heads > 0, dimension > 0, text.attentionHeads.isMultiple(of: heads),
          !draft.layerTypes.contains(type)
            || (heads == shared && dimension == width && draft.attentionHeads.isMultiple(of: heads))
        else { throw EstimationError.invalid("Gemma assistant attention geometry does not match.") }
        let count = Int64(layers.count { $0 == type })
        let rows = global ? tokens : min(tokens, Int64(text.slidingWindow))
        let pair = try product(Limits.pair, Int64(heads), Int64(dimension), bytes)
        cache = try sum(cache, product(count, rows, pair))
      }
      return cache
    }

    private func result(
      tokens: Int, bits: Int, buffers: Reservation, lowerBound: Bool
    ) throws -> ChatMemoryEstimate {
      let total = try sum(weights, padding ?? 0, assistant, buffers.total)
      log.debug("memory.mtp_estimated bytes=\(total, privacy: .public)")
      return ChatMemoryEstimate(
        modelBytes: weights,
        allocatorPaddingBytes: padding,
        outputCastBytes: gguf?.outputCasts,
        layerCastBytes: gguf?.layerCasts,
        draftBytes: assistant,
        cacheBytes: buffers.target,
        draftCacheBytes: buffers.draft,
        promptSnapshotBytes: nil,
        historySnapshotBytes: nil,
        prefillBytes: buffers.prefill,
        decodeBytes: buffers.decode,
        totalBytes: total,
        parallel: Int(slots),
        contextLength: tokens,
        kvBits: bits,
        isLowerBound: lowerBound)
    }
  }
}
