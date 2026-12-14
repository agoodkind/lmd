//
//  ChatMemoryEstimate+Metadata.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "ChatMemoryMetadata")

extension ChatMemoryEstimate {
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

  static let qwen35 = [
    "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
    "qwen3_8", "qwen3_8_text", "qwen3_8_moe", "qwen3_8_moe_text",
  ]

  static func read(
    _ data: Data, dflash: Bool = false, options: ChatLoadOptions? = nil
  ) throws -> Self {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    var isQwen35Root = false
    do {
      let root = try decoder.decode(ChatMemoryEstimate.Discriminator.self, from: data)
      if options?.turboKV == true || options?.kvBits != nil,
        ["qwen4_moe", "qwen4_moe_text", "qwen4exp"].contains(root.modelType)
      {
        throw EstimationError.invalid("Disable cache compression for Qwen4 indexer history.")
      }
      isQwen35Root = qwen35.contains(root.modelType)
      let supported = ["llama", "qwen2", "qwen3", "qwen4_moe", "qwen4_moe_text"] + qwen35
      try validateFamily(root.modelType, options: options)
      guard supported.contains(root.modelType) else {
        throw EstimationError.unsupported(root.modelType)
      }
      let envelope = try decoder.decode(ChatMemoryEstimate.Envelope.self, from: data)
      if dflash, envelope.architectures?.contains("DFlash2DraftModel") != true {
        throw EstimationError.unsupported("Expected a DFlash2DraftModel draft checkpoint.")
      }
      let model = try envelope.textConfig ?? decoder.decode(Self.self, from: data)
      guard supported.contains(model.modelType), !dflash || !model.isQwen35 else {
        throw EstimationError.unsupported(model.modelType)
      }
      try model.validate()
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

  func cacheBits(
    _ options: ChatLoadOptions?,
    request: Int?,
    bounded: Bool,
    gguf: ChatMemoryEstimate.GGUFWorkspace?
  ) throws -> Int {
    if options?.nvfp4KV == true { return ChatMemoryEstimate.Limits.fourBits }
    // A request can override a four-bit default with eight-bit affine storage.
    let requested = request ?? options?.kvBits.map { _ in ChatMemoryEstimate.Limits.eightBits }
    let draft = options?.speculation == .dflash2
    return try precision(requested: requested, bounded: bounded, dflash: draft, gguf: gguf)
  }

  func loadWindow(_ options: ChatLoadOptions?) -> Int? {
    guard let options else { return nil }
    if options.prefillBackend == .specPrefill || options.kvBits != nil || options.nvfp4KV
      || options.stateFormat != nil || options.recurrentSnapshot != nil
    {
      return maxPositionEmbeddings
    }
    return nil
  }

  private static func validateFamily(_ family: String, options: ChatLoadOptions?) throws {
    guard let options else { return }
    let indexed = ["qwen4_moe", "qwen4_moe_text"].contains(family)
    if options.nvfp4KV, !indexed {
      throw EstimationError.invalid("NVFP4 requires Qwen4 MoE attention.")
    }
    if options.recurrentSnapshot == .int8 || options.stateFormat == .bf16,
      !indexed, !qwen35.contains(family)
    {
      throw EstimationError.invalid("Select a supported Qwen model with recurrent state.")
    }
  }

  private func validateCache(
    _ options: ChatLoadOptions?, envelope: ChatMemoryEstimate.Envelope
  ) throws {
    guard let options else { return }
    let recurrent = options.recurrentSnapshot == .int8 || options.stateFormat == .bf16
    guard recurrent || options.nvfp4KV || options.kvBits != nil else { return }
    let textOnly = options.languageOnly || options.streamExperts || options.speculation == .dflash2
    if envelope.visionConfig != nil, !textOnly,
      options.nvfp4KV || (recurrent && (options.promptCacheDiskMB ?? 0) > 0)
    {
      throw EstimationError.invalid("Select language_only for this cache on a vision model.")
    }
    let layout = try cacheLayout(bytes: elementBytes())
    if recurrent, layout.fixed == 0 {
      throw EstimationError.invalid("Select a checkpoint with recurrent layers.")
    }
    if options.nvfp4KV {
      guard isQwen4, layout.attention > 0,
        dimension.isMultiple(of: ChatMemoryEstimate.Limits.nvGroup)
      else { throw EstimationError.invalid("Use Qwen4 MoE attention with 16-element groups.") }
      return
    }
    guard options.kvBits != nil else { return }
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
