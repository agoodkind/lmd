//
//  GGUFVisionCheckpoint.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import LMDWeights
import MLXLMCommon
import MLXNN

public typealias GGUFVisionProjector = LMDWeights.GGUFVisionProjector

// MARK: - GGUFVisionCheckpoint

/// A Qwen language checkpoint and the vision encoder selected for its first shard.
public struct GGUFVisionCheckpoint: Sendable {
  private let text: GGUFCheckpoint
  public let projector: GGUFVisionProjector
  public let configuration: Data
  public let info: GGUFModelInfo

  public var architecture: String { info.architecture }

  public init(url: URL) throws {
    let checkpoint = try GGUFCheckpoint(url: url)
    guard
      let urlForProjector = try GGUFVisionPair.projectorURL(
        for: url,
        architecture: checkpoint.info.architecture
      )
    else {
      throw GGUFError("Select a Qwen3-VL, Qwen3.5 or Qwen4 GGUF with a matching mmproj file.")
    }
    try self.init(text: checkpoint, projectorURL: urlForProjector)
  }

  init(text: GGUFCheckpoint, projectorURL: URL) throws {
    let encoder = try GGUFVisionProjector(
      url: projectorURL,
      outputWidth: text.info.hiddenSize
    )
    let vocabulary = try GGUFTokenizer(archive: text.archive)
    let pair = try GGUFVisionPair(
      archive: text.archive,
      vocabulary: vocabulary,
      layers: text.info.layers,
      headSize: text.info.headSize,
      deepstackCount: encoder.deepstackCount
    )
    self.configuration = try pair.configuration(
      text: text.configuration,
      vision: encoder.configuration,
      vocabulary: vocabulary
    )
    var summary = text.info
    try summary.includeProjector(encoder, url: projectorURL)
    self.info = summary
    self.text = text
    self.projector = encoder
  }

  public func tokenizer(using loader: any TokenizerLoader) async throws -> any Tokenizer {
    try await GGUFTokenizer(archive: text.archive).load(using: loader)
  }

  public func loadPredictionHead(into model: BaseLanguageModel) throws {
    guard case .qwen35(let layout, _) = text.layout else {
      throw GGUFError("Vision MTP requires a Qwen3.5 GGUF.")
    }
    try layout.load(into: model, mtp: true)
    materializeModelForInference(model)
  }

  public func loadLanguage(into model: Module) throws {
    switch text.layout {
    case .dense(let tensors) where architecture == "qwen3vl":
      try GGUFModelWeights(tensors: tensors, embedding: GGUFRowEmbedding.init).install(in: model)
    case .qwen35(let layout, _):
      try layout.load(into: model, removingPrefix: "language_model.")
    case .qwen4:
      guard let qwen = model as? Qwen4MoEModel else {
        throw GGUFError("The GGUF text weights and vision language module do not match.")
      }
      try text.load(into: qwen)
    default:
      throw GGUFError("The GGUF text weights and vision language module do not match.")
    }
  }

  public func materialize(_ model: any LanguageModel) {
    materializeModelForInference(model)
  }
}
