//
//  Glm4VMoEConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

public struct Glm4VMoEConfiguration: Decodable, Sendable {
  let media: Glm4VConfiguration
  let geometry: Glm4VMoEAttentionGeometry
  let feedForward: Glm4VMoEFeedForwardConfiguration

  private enum Keys: String, CodingKey {
    case text = "text_config"
  }

  public var maxPositionEmbeddings: Int { media.maxPositionEmbeddings }
  public var vision: GlmOcrConfiguration.VisionConfiguration { media.vision }
  public var imageMarkers: [String: Int] {
    [
      "<|image|>": media.imageTokenId, "<|begin_of_image|>": media.imageStartTokenId,
      "<|end_of_image|>": media.imageEndTokenId,
    ]
  }

  public struct TextGeometry: Sendable {
    public let hiddenSize: Int
    public let layers: Int
    public let queryHeads: Int
    public let keyValueHeads: Int
    public let headDimension: Int
    public let expertsPerToken: Int
    public let feedForwardWidth: Int
    public let vocabularySize: Int
  }

  public var textGeometry: TextGeometry {
    TextGeometry(
      hiddenSize: geometry.hiddenSize,
      layers: media.text.numHiddenLayers,
      queryHeads: geometry.queryHeads,
      keyValueHeads: geometry.keyValueHeads,
      headDimension: geometry.headDimension,
      expertsPerToken: feedForward.expertsPerToken,
      feedForwardWidth: feedForward.activeExpertWidth,
      vocabularySize: media.text.vocabSize)
  }

  public init(from decoder: any Decoder) throws {
    let parsed = try Glm4VConfiguration(from: decoder, moe: true)
    let fields = try decoder.container(keyedBy: Keys.self)
    feedForward = try fields.decode(Glm4VMoEFeedForwardConfiguration.self, forKey: .text)
    geometry = try Glm4VMoEAttentionGeometry(parsed)
    media = parsed
  }

  public func validate(processor: GlmOcrProcessorConfiguration) throws {
    try media.validate(processor: processor)
  }
}

// MARK: - Glm4VMoETextDecoder

final class Glm4VMoETextDecoder: Module, GlmTextDecoder {
  @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
  let layers: [Glm4VMoELanguageDecoderLayer]
  let norm: RMSNorm
  var adapterLayers: [Module] { layers }

  init(_ configuration: Glm4VMoEConfiguration) throws {
    let text = configuration.media.text
    _embedTokens.wrappedValue = Embedding(
      embeddingCount: text.vocabSize, dimensions: text.hiddenSize)
    layers = try (0..<text.numHiddenLayers).map { index in
      try Glm4VMoELanguageDecoderLayer(
        geometry: configuration.geometry,
        normEps: text.rmsNormEps,
        feedForward: configuration.feedForward,
        layerIndex: index)
    }
    norm = RMSNorm(dimensions: text.hiddenSize, eps: text.rmsNormEps)
  }

  func callAsFunction(
    _ inputs: MLXArray?, cache: [KVCache]?, inputEmbedding: MLXArray?, positionIds: MLXArray?
  ) -> MLXArray {
    var hidden: MLXArray
    if let inputEmbedding {
      hidden = inputEmbedding
    } else {
      precondition(inputs != nil, "Provide GLM-4V MoE tokens or prepared embeddings.")
      hidden = embedTokens(inputs.unsafelyUnwrapped)
    }
    let positions: MLXArray
    if let positionIds {
      positions = positionIds
    } else {
      let (batch, length) = (hidden.dim(0), hidden.dim(1))
      let offset = cache?.first?.offset ?? 0
      let sequential = MLXArray(Int32(offset)..<Int32(offset + length))
      positions = broadcast(
        sequential.reshaped(1, 1, length), to: [Glm4VLimits.axes, batch, length])
    }
    let mask = createAttentionMask(h: hidden, cache: cache?.first)
    for (index, layer) in layers.enumerated() {
      hidden = layer(hidden, positions: positions, mask: mask, cache: cache?[index])
    }
    return norm(hidden)
  }
}
