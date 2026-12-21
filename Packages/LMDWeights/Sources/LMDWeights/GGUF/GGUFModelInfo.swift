//
//  GGUFModelInfo.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF

/// Inspect the checkpoint layout and rotary frequencies without allocating MLX weights.
public struct GGUFModelInfo: Sendable {
  public let architecture: String
  public private(set) var weightBytes: Int64
  public private(set) var projectorURL: URL?
  public private(set) var textShardURLs: [URL] = []
  public let contextLength: Int
  public let hiddenSize: Int
  public let layers: Int
  public private(set) var mtpLayers = 0
  public let attentionHeads: Int
  public let kvHeads: Int
  public let headSize: Int
  public let intermediateSize: Int
  public let vocabularySize: Int
  public let bitsPerWeight: Int
  public let expertCount: Int?
  public let activeExpertCount: Int?
  public let configuration: Data
  public private(set) var decodedBufferSizes: [Int64]
  public private(set) var embeddingRows: [GGUFRowWorkspace] = []
  public private(set) var visionConfiguration: Data?
  public private(set) var processorConfiguration: Data?
  public private(set) var float32Vision = false
  public private(set) var casts = GGUFCastWorkspace()

  /// The resident buffer totals exclude routed stacks when the caller streams experts.
  public private(set) var expertStreaming: ExpertReservation?

  public static func measure(_ tensors: some Sequence<GGUFArchive.Tensor>) throws -> GGUFBufferPlan
  {
    try GGUFBufferPlan(tensors)
  }

  public mutating func streamingLayout(layers: [GGUFExpertLayer]) throws -> GGUFExpertLayout {
    let layout = try GGUFExpertLayout(
      layers: layers,
      expertCount: expertCount,
      activeExpertCount: activeExpertCount,
      layerCount: self.layers,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize)
    expertStreaming = layout.reservation
    return layout
  }

  public mutating func includePrediction(_ tensors: [GGUFArchive.Tensor]) throws {
    let plan = try Self.measure(tensors)
    weightBytes = plan.bytes
    decodedBufferSizes = plan.buffers
    embeddingRows = plan.rows
  }

  public mutating func includeProjector(_ projector: GGUFVisionProjector, url: URL) throws {
    guard projector.weightBytes <= Int64.max - weightBytes else {
      throw GGUFError("Combined vision and language weight size exceeds Int64.")
    }
    projectorURL = url
    weightBytes += projector.weightBytes
    decodedBufferSizes = (decodedBufferSizes + projector.decodedBufferSizes).sorted(by: >)
  }

  public mutating func finishInspection(
    archive: GGUFArchive,
    projector: GGUFVisionProjector?
  ) throws {
    if let projector {
      visionConfiguration = projector.configuration
      processorConfiguration = projector.processorConfiguration
      float32Vision = projector.float32Vision
    }
    textShardURLs = archive.shardURLs
    let tensors = archive.tensors
    casts = try GGUFCastWorkspace(
      architecture: architecture,
      layers: layers,
      float32Embedding: tensors["token_embd.weight"]?.rowPrecision == .float32
    ) { key in
      tensors[key].map { ($0.shape, $0.storage) }
    }
  }
}

// MARK: - GGUFModelInfo

extension GGUFModelInfo {
  private static func headSize(for config: some GGUFQwen35Dimensions) throws -> Int {
    guard let width = config.headDim else { throw GGUFError("Missing Qwen3.5 head dimension.") }
    return width
  }

  public init(dense layout: GGUFDenseLayout) throws {
    let size = try Self.measure(layout.weights.values)
    self.init(
      architecture: layout.architecture,
      weightBytes: size.bytes,
      contextLength: layout.context,
      hiddenSize: layout.hidden,
      layers: layout.count,
      attentionHeads: layout.heads,
      kvHeads: layout.kvHeads,
      headSize: layout.head,
      intermediateSize: layout.intermediate,
      vocabularySize: layout.vocab,
      bitsPerWeight: size.bits,
      expertCount: nil,
      activeExpertCount: nil,
      configuration: layout.configuration,
      decodedBufferSizes: size.buffers,
      embeddingRows: size.rows)
  }

  public init(
    qwen4 config: Qwen4MoEConfiguration,
    metadata: GGUFQwenMetadata,
    configuration: Data,
    buffers: [GGUFArchive.Tensor]
  ) throws {
    let size = try Self.measure(buffers)
    self.init(
      architecture: "qwen4exp",
      weightBytes: size.bytes,
      contextLength: try metadata.number("context_length"),
      hiddenSize: config.hiddenSize,
      layers: config.numHiddenLayers,
      attentionHeads: config.numAttentionHeads,
      kvHeads: config.numKeyValueHeads,
      headSize: config.headDim,
      intermediateSize: config.moeIntermediateSize,
      vocabularySize: config.vocabSize,
      bitsPerWeight: size.bits,
      expertCount: config.numExperts,
      activeExpertCount: config.numExpertsPerTok,
      configuration: configuration,
      decodedBufferSizes: size.buffers,
      embeddingRows: size.rows)
  }

  public init(
    qwen35 config: some GGUFQwen35Dimensions,
    architecture: String,
    contextLength: Int,
    expertsPerToken: Int,
    configuration: Data,
    buffers: [GGUFArchive.Tensor]
  ) throws {
    let size = try Self.measure(buffers)
    let moe = architecture == "qwen35moe"
    self.init(
      architecture: architecture,
      weightBytes: size.bytes,
      contextLength: contextLength,
      hiddenSize: config.hiddenSize,
      layers: config.hiddenLayers,
      mtpLayers: config.mtpNumHiddenLayers,
      attentionHeads: config.attentionHeads,
      kvHeads: config.kvHeads,
      headSize: try Self.headSize(for: config),
      intermediateSize: moe ? config.moeIntermediateSize : config.intermediateSize,
      vocabularySize: config.vocabularySize,
      bitsPerWeight: size.bits,
      expertCount: moe ? config.numExperts : nil,
      activeExpertCount: moe ? expertsPerToken : nil,
      configuration: configuration,
      decodedBufferSizes: size.buffers,
      embeddingRows: size.rows)
  }
}
