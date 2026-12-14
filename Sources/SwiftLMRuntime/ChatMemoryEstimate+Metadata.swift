//
//  ChatMemoryEstimate+Metadata.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "ChatMemoryMetadata")

extension ChatMemoryEstimate {
  struct Discriminator: Decodable {
    let modelType: String
  }

  struct Envelope: Decodable {
    let architectures: [String]?
    let textConfig: Model?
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
      if options?.turboKV == true,
        ["qwen4_moe", "qwen4_moe_text", "qwen4exp"].contains(root.modelType)
      {
        throw EstimationError.invalid("Disable TurboQuant for Qwen4 indexer history.")
      }
      isQwen35Root = qwen35.contains(root.modelType)
      let supported = ["llama", "qwen2", "qwen3", "qwen4_moe", "qwen4_moe_text"] + qwen35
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
