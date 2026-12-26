//
//  GGUFVision.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

public enum GGUFVision {
  /// Load the embedded Qwen3.5 prediction layer with the vision target's rotary offsets.
  public static func loadMTPDrafter(from url: URL) throws -> MTPDrafterContainer {
    let checkpoint = try GGUFVisionCheckpoint(url: url)
    guard checkpoint.info.mtpLayers == 1 else {
      throw VLMError.processing("Choose a Qwen3.5 GGUF with an embedded prediction layer.")
    }
    let config = try JSONDecoder().decode(
      MLXVLM.Qwen35Configuration.self, from: checkpoint.configuration)
    let drafter = Qwen35VLMNextNDraftModel(config, preconvertedNorms: true)
    try checkpoint.loadPredictionHead(into: drafter)
    return MTPDrafterContainer(
      context: .init(configuration: .init(directory: url), model: drafter))
  }

  private static let channels = 3
  private static let rotaryMultiple = 4
  private static let markerCount = 4

  static func loadContext(
    _ configuration: ResolvedModelConfiguration,
    tokenizerLoader: any TokenizerLoader
  ) async throws -> sending ModelContext {
    let modelDirectory = configuration.modelDirectory
    guard configuration.excludedComponents.isEmpty else {
      throw VLMError.processing(
        "GGUF vision requires the full model.")
    }
    let checkpoint = try GGUFVisionCheckpoint(url: modelDirectory)
    let baseConfig = try JSONDecoder().decode(
      BaseConfiguration.self, from: checkpoint.configuration)
    let tokenizer: any Tokenizer
    if configuration.tokenizerDirectory == modelDirectory {
      tokenizer = try await checkpoint.tokenizer(using: tokenizerLoader)
    } else {
      tokenizer = try await tokenizerLoader.load(from: configuration.tokenizerDirectory)
    }
    let (model, processor) = try GGUFVision.load(checkpoint, tokenizer: tokenizer)
    checkpoint.materialize(model)
    try model.validate(tokenizer: tokenizer)
    return VLMModelFactory.shared.makeContext(
      configuration: configuration,
      baseConfig: baseConfig,
      eosTokenIds: baseConfig.effectiveEOSTokenIds,
      model: model,
      baseProcessor: processor,
      tokenizer: tokenizer,
      ggufProjectorURL: checkpoint.info.projectorURL)
  }

  private struct Text: Decodable {
    let vocabulary: Int
    let width: Int

    enum CodingKeys: String, CodingKey {
      case vocabulary = "vocab_size"
      case width = "hidden_size"
    }
  }

  private struct Metadata: Decodable {
    let text: Text
    let vision: Qwen3VLConfiguration.VisionConfiguration
    let image: Int
    let video: Int
    let start: Int
    let end: Int?

    enum CodingKeys: String, CodingKey {
      case text = "text_config"
      case vision = "vision_config"
      case image = "image_token_id"
      case video = "video_token_id"
      case start = "vision_start_token_id"
      case end = "vision_end_token_id"
    }
  }

  private static func load(_ checkpoint: GGUFVisionCheckpoint, tokenizer: any Tokenizer) throws
    -> (model: any LanguageModel, processor: any UserInputProcessor)
  {
    let decoder = JSONDecoder()
    let metadata = try decoder.decode(Metadata.self, from: checkpoint.configuration)
    let processor = try decoder.decode(
      Qwen3VLProcessorConfiguration.self, from: checkpoint.projector.processorConfiguration)
    try validate(metadata, processor: processor)
    try validateTokens(metadata, tokenizer: tokenizer)

    let model: any VLMModel
    switch checkpoint.architecture {
    case "qwen3vl":
      let config = try decoder.decode(
        Qwen3VLConfiguration.self, from: checkpoint.configuration)
      model = Qwen3VL(config)
    case "qwen4exp":
      model = try Qwen4MoEVisionModel.makeModel(checkpoint.configuration)
    case "qwen35", "qwen35moe":
      let config = try decoder.decode(
        MLXVLM.Qwen35Configuration.self, from: checkpoint.configuration)
      model = Qwen35.gguf(config, moe: checkpoint.architecture == "qwen35moe")
    default:
      throw VLMError.processing(
        "Unsupported GGUF vision architecture: \(checkpoint.architecture).")
    }

    let children = model.children()
    guard case .value(let language) = children["language_model"],
      case .value(let vision) = children["vision_tower"]
    else {
      throw VLMError.processing("Qwen GGUF requires both language and vision weights.")
    }
    try checkpoint.loadLanguage(into: language)
    try checkpoint.projector.load(into: vision)
    if model is Qwen4MoEVisionModel {
      return (model, Qwen4VLProcessor(processor, tokenizer: tokenizer))
    }
    return (model, Qwen3VLProcessor(processor, tokenizer: tokenizer))
  }

  private static func validate(
    _ metadata: Metadata, processor: Qwen3VLProcessorConfiguration
  ) throws {
    let vision = metadata.vision
    guard vision.numPositionEmbeddings > 0 else {
      throw VLMError.processing("The GGUF vision model needs a position grid.")
    }
    let side = Double(vision.numPositionEmbeddings).squareRoot()
    guard side.rounded() == side, vision.depth > 0, vision.hiddenSize > 0,
      vision.intermediateSize > 0, vision.numHeads > 0,
      vision.hiddenSize.isMultiple(of: vision.numHeads),
      (vision.hiddenSize / vision.numHeads).isMultiple(of: rotaryMultiple),
      vision.outHiddenSize == metadata.text.width, vision.inChannels == channels
    else {
      throw VLMError.processing("Invalid GGUF vision dimensions or text projection width.")
    }
    guard processor.patchSize > 0, processor.mergeSize > 0, processor.temporalPatchSize > 0,
      processor.patchSize == vision.patchSize,
      processor.mergeSize == vision.spatialMergeSize,
      processor.temporalPatchSize == vision.temporalPatchSize,
      processor.imageMean.count == channels, processor.imageMean.allSatisfy(\.isFinite),
      processor.imageStd.count == channels,
      processor.imageStd.allSatisfy({ $0.isFinite && $0 > 0 }),
      processor.minPixels > 0, processor.maxPixels >= processor.minPixels
    else {
      throw VLMError.processing("The GGUF image processor does not match the vision model.")
    }
  }

  private static func validateTokens(_ metadata: Metadata, tokenizer: any Tokenizer) throws {
    guard let end = tokenizer.convertTokenToId("<|vision_end|>"),
      metadata.end == nil || metadata.end == end,
      tokenizer.convertTokenToId("<|vision_start|>") == metadata.start,
      tokenizer.convertTokenToId("<|image_pad|>") == metadata.image,
      tokenizer.convertTokenToId("<|video_pad|>") == metadata.video
    else {
      throw VLMError.processing("The tokenizer and GGUF vision token IDs do not match.")
    }
    let ids = Set([metadata.start, metadata.image, metadata.video, end])
    guard metadata.text.vocabulary > 0, ids.count == markerCount,
      ids.allSatisfy((0..<metadata.text.vocabulary).contains)
    else {
      throw VLMError.processing("GGUF vision tokens require four distinct vocabulary IDs.")
    }
    // QwenVL expands each image placeholder by encoding its complete delimiter sequence.
    guard
      tokenizer.encode(text: "<|vision_start|><|image_pad|><|vision_end|>")
        == [metadata.start, metadata.image, end],
      tokenizer.encode(
        text: "<|vision_start|><|video_pad|><|vision_end|>", addSpecialTokens: false)
        == [metadata.start, metadata.video, end]
    else {
      throw VLMError.processing(
        "The tokenizer must encode each GGUF vision marker as one token.")
    }
  }
}
