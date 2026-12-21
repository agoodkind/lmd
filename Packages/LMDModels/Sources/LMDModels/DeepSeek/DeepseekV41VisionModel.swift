//
//  DeepseekV41VisionModel.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//
//  SPDX-License-Identifier: MIT
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

struct DeepseekV41VisionCheckpoint: Decodable, Sendable {
  let language: DeepseekV41Configuration
  let geometry: DeepseekV41VisionGeometry
  let imageToken: Int
  let preprocessor: DeepseekV41ImagePreprocessor

  private enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case vision = "vision_config"
    case imageToken = "image_token_id"
    case languageOnly = "language_model_only"
  }

  struct Vision: Decodable {
    let width: Int
    let heads: Int
    let depth: Int
    let intermediate: Int
    let patch: Int
    let theta: Float?
    let merge: Int
    let minPixels: Int?
    let maxImageTokens: Int?
    let maxAspectRatio: Double?

    enum CodingKeys: String, CodingKey {
      case width = "hidden_size"
      case heads = "num_attention_heads"
      case depth = "num_hidden_layers"
      case intermediate = "intermediate_size"
      case patch = "patch_size"
      case theta = "rope_theta"
      case merge = "downsample_ratio"
      case minPixels = "min_pixels"
      case maxImageTokens = "max_image_tokens"
      case maxAspectRatio = "max_wh_ratio"
    }
  }

  init(from decoder: any Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    let family = try fields.decode(String.self, forKey: .modelType)
    let image = try fields.decode(Vision.self, forKey: .vision)
    language = try DeepseekV41Configuration(from: decoder)
    try language.validateModelConfiguration()
    imageToken = try fields.decode(Int.self, forKey: .imageToken)
    let languageOnly = try fields.decodeIfPresent(Bool.self, forKey: .languageOnly) ?? false
    guard family == "deepseek_v41", !languageOnly,
      (0..<language.text.vocabulary).contains(imageToken)
    else {
      throw VLMError.processing("Check the DeepSeek V4.1 vision checkpoint and image token.")
    }
    geometry = try .init(image, languageWidth: language.text.hiddenSize)
    let defaultPixels = 295_936
    let defaultImageTokens = 1_024
    preprocessor = try .init(
      geometry: geometry,
      minimumPixels: image.minPixels ?? defaultPixels,
      maximumTokens: image.maxImageTokens ?? defaultImageTokens,
      maximumAspectRatio: image.maxAspectRatio)
  }

  static let imageMarker = "<｜deepseek_image｜>"

  func validate(tokenizer: any Tokenizer) throws {
    guard tokenizer.convertTokenToId(Self.imageMarker) == imageToken,
      tokenizer.encode(text: Self.imageMarker, addSpecialTokens: false) == [imageToken]
    else { throw VLMError.processing("Use the tokenizer for this DeepSeek V4.1 image checkpoint.") }
  }
}

// MARK: - DeepseekV41VisionModel

final class DeepseekV41VisionModel: Module, VLMDirectoryPreparing, VLMProcessorMetadataProviding {
  let configuration: DeepseekV41VisionCheckpoint
  @ModuleInfo(key: "language_model") var language: DeepseekV41Model
  let media: DeepseekV41VisionEmbedding

  init(_ config: DeepseekV41VisionCheckpoint) {
    configuration = config
    _language.wrappedValue = DeepseekV41Model(config.language)
    media = DeepseekV41VisionEmbedding(config.geometry)
  }

  var loraLayers: [Module] { language.loraLayers }
  var excludedCheckpointNamespaces: [String] { ["mtp", "language_model.mtp"] }

  static func processorConfiguration(in _: URL, context: VLMProcessorLoadingContext)
    -> VLMProcessorConfiguration
  {
    VLMProcessorConfiguration(
      data: context.configurationData, processorType: "DeepseekV41VisionProcessor")
  }

  func prepareModelDirectory(_ directory: URL) throws {
    try language.prepareModelDirectory(directory)
  }

  func validate(tokenizer: any Tokenizer) throws {
    try configuration.validate(tokenizer: tokenizer)
  }

  func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try language.newCache(parameters: parameters)
  }

  func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput
  {
    language(input, cache: cache, state: state)
  }

  func nextTokenLogits(
    _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
  ) -> LMOutput {
    language.nextTokenLogits(input, cache: cache, state: state)
  }

  func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    let text = try checkpoint.mapNames { key in
      if DeepseekV41VisionAdmission.visualTensorName(key) != nil { return nil }
      return key.hasPrefix("language_model.")
        ? String(key.dropFirst("language_model.".count)) : key
    }
    var result = try language.prepareCheckpoint(text).mapNames { "language_model." + $0 }
    let visual = try checkpoint.mapNames(DeepseekV41VisionAdmission.visualTensorName)
    let expected = Dictionary(uniqueKeysWithValues: media.parameters().flattened())
    guard visual.weights.count == expected.count else {
      throw VLMError.processing("Provide the complete DeepSeek V4.1 vision tensor set.")
    }
    for (key, parameter) in expected {
      guard let tensor = visual.weights[key], tensor.dtype.isFloatingPoint,
        tensor.shape == parameter.shape
      else { throw VLMError.processing("Check DeepSeek V4.1 vision tensor \(key).") }
      result.weights["media." + key] = tensor
    }
    return result
  }

  func prepare(
    _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    let tokens = input.text.tokens
    let batchedRank = 2
    guard input.video == nil, input.audio == nil, input.text.masksNothing,
      tokens.ndim == batchedRank, tokens.dim(0) == 1, tokens.dim(1) > 0
    else { throw VLMError.processing("Use one DeepSeek V4.1 text or image prompt.") }
    guard let image = input.image else {
      guard !any(tokens .== configuration.imageToken).item(Bool.self) else {
        throw VLMError.processing("Provide pixels for each DeepSeek V4.1 image marker.")
      }
      let text = LMInput(tokens: tokens[0])
      return try language.prepare(text, cache: cache, state: state, prefill: prefill)
    }
    let prompt = try DeepseekV41ImagePrompt(
      expanded: tokens.asArray(Int.self),
      imageToken: configuration.imageToken,
      images: splitImages(image))
    return try language.prepareVision(tokens, cache: cache, prefill: prefill) { embeddings in
      try prompt.insert(into: embeddings, using: media)
    }
  }

  private func splitImages(_ image: LMInput.ProcessedImage) throws -> [DeepseekV41PreparedImage] {
    let size = configuration.geometry.patchSize
    let patches = image.pixels
    let patchRank = 4
    let channels = 3
    guard patches.ndim == patchRank, patches.dtype.isFloatingPoint,
      Array(patches.shape.dropFirst()) == [channels, size, size],
      let frames = image.frames, !frames.isEmpty
    else {
      throw VLMError.processing("Check the DeepSeek V4.1 image patch tensor and grids.")
    }
    var start = 0
    let images = try frames.map { frame in
      let plan = try configuration.preprocessor.planForPatches(
        rows: frame.h, columns: frame.w)
      guard frame.t == 1, frame.h <= (patches.dim(0) - start) / frame.w else {
        throw VLMError.processing("Check the DeepSeek V4.1 image patch count.")
      }
      let end = start + frame.h * frame.w
      defer { start = end }
      let pixels = patches[start..<end, 0..., 0..., 0...]
      return DeepseekV41PreparedImage(plan: plan, patches: pixels)
    }
    guard start == patches.dim(0) else {
      throw VLMError.processing("DeepSeek V4.1 received unused image patches.")
    }
    return images
  }
}

// MARK: - DeepseekV41VisionProcessor

struct DeepseekV41VisionProcessor: UserInputProcessor {
  let configuration: DeepseekV41VisionCheckpoint
  let tokenizer: any Tokenizer

  func prepare(input: UserInput) throws -> LMInput {
    guard input.videos.isEmpty, input.audios.isEmpty else {
      throw VLMError.processing("DeepSeek V4.1 accepts text and images.")
    }
    let ids: [Int]
    if case .text(let rendered) = input.prompt {
      ids = tokenizer.encode(text: rendered, addSpecialTokens: false)
    } else {
      let messages = Qwen2VLMessageGenerator().generate(from: input)
      ids = try tokenizer.applyChatTemplate(
        messages: messages, tools: input.tools, additionalContext: input.additionalContext)
    }
    try Task.checkCancellation()
    let images = try input.images.map { image in
      try Task.checkCancellation()
      return try configuration.preprocessor.prepare(image.asCIImage())
    }
    let prompt = try DeepseekV41ImagePrompt(
      tokens: ids, imageToken: configuration.imageToken, images: images)
    guard !prompt.tokens.isEmpty,
      prompt.tokens.count <= configuration.language.maxPositionEmbeddings
    else { throw VLMError.processing("Check the expanded DeepSeek V4.1 prompt length.") }
    let tokens = MLXArray(prompt.tokens).expandedDimensions(axis: 0)
    guard !images.isEmpty else { return LMInput(tokens: tokens) }
    return LMInput(
      text: .init(tokens: tokens),
      image: .init(
        pixels: concatenated(images.map(\.patches)),
        frames: images.map { THW(1, $0.plan.patchRows, $0.plan.patchColumns) }))
  }
}

// MARK: - VLMModelFactory

extension VLMModelFactory {
  public static func deepseekV41VisionContextLimit(for model: any LanguageModel) -> Int? {
    (model as? DeepseekV41VisionModel)?.configuration.language.maxPositionEmbeddings
  }

  static func registerDeepSeekV41Vision() async {
    await VLMTypeRegistry.shared.registerModelType("deepseek_v41") { data in
      let config = try JSONDecoder.json5().decode(DeepseekV41VisionCheckpoint.self, from: data)
      return DeepseekV41VisionModel(config)
    }
    let processor = "DeepseekV41VisionProcessor"
    await VLMProcessorTypeRegistry.shared.registerProcessorType(processor) { data, tokenizer in
      let config = try JSONDecoder.json5().decode(DeepseekV41VisionCheckpoint.self, from: data)
      return DeepseekV41VisionProcessor(configuration: config, tokenizer: tokenizer)
    }
  }
}
