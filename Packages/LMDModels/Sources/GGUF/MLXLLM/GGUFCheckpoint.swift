//
//  GGUFCheckpoint.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import LMDWeights
import MLXLMCommon
import MLXNN

extension Qwen35TextConfiguration: GGUFQwen35Dimensions {}

// MARK: - GGUFCheckpoint

struct GGUFCheckpoint: Sendable {
  /// The model and its weights must share one expert reader.
  @TaskLocal static var streamed: GGUFCheckpoint?

  let archive: GGUFArchive
  let info: GGUFModelInfo
  let expertStreaming: Qwen4ExpertStreaming?
  let layout: Layout

  var configuration: Data { info.configuration }

  enum Layout: Sendable {
    case dense([String: GGUFArchive.Tensor])
    case qwen35(GGUFHybridLayout, Qwen35TextConfiguration)
    case qwen4(GGUFHybridLayout, Qwen4MoEConfiguration)

    func adapterShape(_ path: String) -> [Int]? {
      switch self {
      case .dense(let tensors): tensors[path]?.shape
      case .qwen35(let layout, _), .qwen4(let layout, _): layout.adapterShape(path)
      }
    }
  }

  init(url: URL, streamExperts: Bool = false) throws {
    try self.init(archive: GGUFArchive(url: url, streamExperts: streamExperts))
  }

  init(archive file: GGUFArchive) throws {
    if file.streamExperts {
      guard case .text(let type) = file.metadata["general.architecture"],
        type == "qwen4exp" || type == "qwen35moe"
      else { throw GGUFError("Stream experts from Qwen4 MoE or Qwen3.5 MoE GGUF.") }
    }
    archive = file
    let plan = try Self.plan(file)
    layout = plan.layout
    var metadata = plan.info
    switch layout {
    case .dense:
      expertStreaming = nil
    case .qwen35(let hybrid, _), .qwen4(let hybrid, _):
      if file.streamExperts {
        expertStreaming = try Qwen4ExpertStreaming(
          gguf: metadata.streamingLayout(layers: hybrid.routedLayers)
        )
      } else {
        expertStreaming = nil
      }
    }
    info = metadata
  }

  private static func plan(_ archive: GGUFArchive) throws -> (layout: Layout, info: GGUFModelInfo) {
    let budget = GGUFRowEmbedding.defaultBudget
    switch archive.metadata["general.architecture"] {
    case .text("qwen4exp"):
      let metadata = try GGUFQwenMetadata(metadata: archive.metadata, tensors: archive.tensors)
      let tokenizer = try GGUFVocabulary(archive: archive)
      let data = try metadata.qwen4Configuration(tokenizer: tokenizer)
      let config = try Qwen4MoEConfiguration.decode(data, using: JSONDecoder())
      let weights = try GGUFHybridLayout(
        archive: archive,
        metadata: metadata,
        config: config,
        rowBudget: budget
      )
      let summary = try GGUFModelInfo(
        qwen4: config,
        metadata: metadata,
        configuration: data,
        buffers: weights.buffers
      )
      return (.qwen4(weights, config), summary)
    case .text(let arch) where arch == "qwen35" || arch == "qwen35moe":
      let tokenizer = try GGUFVocabulary(archive: archive)
      let metadata = try GGUFQwenMetadata(metadata: archive.metadata, tensors: archive.tensors)
      let data = try metadata.qwen35Configuration(tokenizer: tokenizer)
      let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: data)
      let weights = try config.layout(for: archive, includePrediction: false)
      let summary = try GGUFModelInfo(
        qwen35: config,
        architecture: arch,
        contextLength: config.maxPositionEmbeddings,
        expertsPerToken: config.numExpertsPerTok,
        configuration: data,
        buffers: weights.buffers
      )
      return (.qwen35(weights, config), summary)
    default:
      let weights = try GGUFDenseLayout(archive, rowBudget: budget)
      return (.dense(weights.weights), try GGUFModelInfo(dense: weights))
    }
  }

  func streamingModel() throws -> any LanguageModel {
    guard let expertStreaming else {
      throw GGUFError("Initialize the GGUF expert layout before loading.")
    }
    switch layout {
    case .qwen4(_, let config):
      return Qwen4MoEModel(config, streaming: expertStreaming)
    case .qwen35:
      let config = try JSONDecoder().decode(Qwen35Configuration.self, from: configuration)
      return Qwen35MoEModel(config, streaming: expertStreaming)
    case .dense:
      throw GGUFError("Unsupported GGUF expert architecture.")
    }
  }

  func load(into model: LanguageModel) throws {
    let attached =
      (model as? Qwen4MoEModel)?.expertStreaming ?? (model as? Qwen35Model)?.expertStreaming
    guard attached === expertStreaming else {
      throw GGUFError("Load the model with its own GGUF expert layout.")
    }
    switch layout {
    case .dense(let tensors):
      try GGUFModelWeights(tensors: tensors, embedding: GGUFRowEmbedding.init).install(in: model)
    case .qwen35(let layout, _):
      guard model is Qwen35Model, (model is Qwen35MoEModel) == (info.expertCount != nil)
      else { throw GGUFError("The Qwen3.5 model type does not match its expert configuration.") }
      try layout.load(into: model)
    case .qwen4(let layout, _):
      guard let network = model as? Qwen4MoEModel else {
        throw GGUFError("Use Qwen4 MoE for qwen4exp weights.")
      }
      try layout.load(into: network)
    }
    materializeModelForInference(model)
  }
}

// MARK: - Qwen35TextConfiguration

extension Qwen35TextConfiguration {
  func layout(for archive: GGUFArchive, includePrediction: Bool) throws -> GGUFHybridLayout {
    try GGUFHybridLayout(
      archive: archive,
      config: self,
      rowBudget: GGUFRowEmbedding.defaultBudget,
      includePrediction: includePrediction,
      dedicated: mtpUseDedicatedEmbeddings
    )
  }
}

// MARK: - GGUFHybridLayout

extension GGUFHybridLayout {
  func load(into model: Module, removingPrefix prefix: String = "", mtp: Bool = false) throws {
    if let layer = firstEmbeddingLayer {
      guard let target = model as? Qwen4MoEModel,
        let table = target.model.layers[layer - 1].ple?.embedding,
        table.sizes == sizes, table.multipliers == multipliers.map(Int64.init)
      else { throw GGUFError("Qwen4 PLE hash constants do not match the native model.") }
    }
    try GGUFModelWeights(
      layout: self,
      removingPrefix: prefix,
      prediction: mtp,
      embedding: GGUFRowEmbedding.init
    ).install(in: model, rotation: rotation)
  }
}
