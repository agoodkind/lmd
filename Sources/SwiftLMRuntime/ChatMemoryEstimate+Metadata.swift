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
      if options?.recurrentSnapshot == .int8, !isQwen35Root,
        !["qwen4_moe", "qwen4_moe_text"].contains(root.modelType)
      {
        throw EstimationError.invalid("INT8 snapshots require Qwen recurrent state.")
      }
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

  private func validateCache(
    _ options: ChatLoadOptions?, envelope: ChatMemoryEstimate.Envelope
  ) throws {
    guard let options, options.kvBits != nil || options.recurrentSnapshot == .int8 else { return }
    let layout = try cacheLayout(bytes: elementBytes())
    if options.recurrentSnapshot == .int8 {
      guard layout.fixed > 0 else {
        throw EstimationError.invalid("INT8 snapshots require a model with recurrent state.")
      }
      return
    }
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
