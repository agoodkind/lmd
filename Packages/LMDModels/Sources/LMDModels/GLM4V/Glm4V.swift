//
//  Glm4V.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import MLXVLM

extension LMDModelTypes {
  static func registerGlm4V() async {
    let models = VLMTypeRegistry.shared
    await models.registerModelType("glm4v") { data in
      let config = try JSONDecoder.json5().decode(Glm4VConfiguration.self, from: data)
      return Glm4V(config)
    }
    await models.registerModelType("glm4v_moe") { data in
      let config = try JSONDecoder.json5().decode(Glm4VMoEConfiguration.self, from: data)
      return try Glm4V(config)
    }
    let processors = VLMProcessorTypeRegistry.shared
    await processors.registerProcessorType("Glm4vProcessor") { data, tokenizer in
      let settings = try JSONDecoder.json5().decode(GlmOcrProcessorConfiguration.self, from: data)
      return GlmOcrProcessor(settings, tokenizer: tokenizer)
    }
  }
}

// MARK: - Glm4V

public final class Glm4V: GlmOcr, VLMProcessorConfiguring {
  private let media: Glm4VConfiguration
  private let feedForward: Glm4VMoEFeedForwardConfiguration?
  public var maxPositionEmbeddings: Int { media.maxPositionEmbeddings }

  init(_ layout: Glm4VConfiguration) {
    media = layout
    feedForward = nil
    super.init(layout.backbone, positions: layout.positions(.bilinearZero), text: nil)
  }

  init(_ layout: Glm4VMoEConfiguration) throws {
    media = layout.media
    feedForward = layout.feedForward
    let decoder = try Glm4VMoETextDecoder(layout)
    super.init(
      layout.media.backbone,
      positions: layout.media.positions(.bicubicBorder),
      text: decoder)
  }

  override public func validate(tokenizer: any Tokenizer) throws {
    try media.validate(tokenizer: tokenizer)
  }

  override public func validate(input: LMInput, offset: Int) throws {
    try media.validate(input: input, offset: offset)
  }

  public func configuredProcessor(
    _ processor: any UserInputProcessor,
    in _: URL,
    tokenizerDirectory _: URL
  ) throws -> any UserInputProcessor {
    guard let image = processor as? GlmOcrProcessor else {
      throw ModelFactoryError.invalidConfiguration("Select a GLM-4V image processor.")
    }
    try media.validate(processor: image.config)
    return Glm4VProcessor(media: media, image: image)
  }

  override public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    var result = try Glm4VCheckpoint.canonical(checkpoint)
    if let feedForward {
      for index in 0..<media.text.numHiddenLayers where feedForward.usesExperts(at: index) {
        result = try feedForward.stackExperts(
          in: result, layerPath: "language_model.model.layers.\(index)")
      }
    }
    return try Glm4VCheckpoint.validate(result, model: self)
  }
}

// MARK: - Glm4VProcessor

private struct Glm4VProcessor: UserInputProcessor {
  let media: Glm4VConfiguration
  let image: GlmOcrProcessor

  func prepare(input: UserInput) throws -> LMInput {
    try media.prepare(input, processor: image, tokenizer: image.tokenizer)
  }
}
