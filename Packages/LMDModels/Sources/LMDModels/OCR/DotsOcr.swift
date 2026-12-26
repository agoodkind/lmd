//
//  DotsOcr.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//
//  This implementation adapts mlx-vlm's models/dots_ocr.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

extension LMDModelTypes {
  static func registerDotsOcr() async {
    _ = dotsResolver
    await VLMTypeRegistry.shared.registerModelType("dots_ocr") { data in
      let config = try JSONDecoder.json5().decode(DotsOcrConfiguration.self, from: data)
      return DotsOcr(config)
    }
    let processors = VLMProcessorTypeRegistry.shared
    await processors.registerProcessorType("DotsVLProcessor") { data, tokenizer in
      let config = try JSONDecoder.json5().decode(DotsOcrProcessorConfiguration.self, from: data)
      return DotsOcrProcessor(
        config,
        tokenizer: tokenizer)
    }
  }

  private static let dotsResolver: Void = VLMProcessorLoadingRegistry.shared.register(
    ModelTypeProcessorResolver(processorTypes: ["dots_ocr": "DotsVLProcessor"]))
}

private let defaultImageToken = "<|imgpad|>"

private func imageMarker(_ marker: String, using tokenizer: any Tokenizer) throws -> Int {
  guard !marker.isEmpty, let id = tokenizer.convertTokenToId(marker), id >= 0,
    id != tokenizer.unknownTokenId, tokenizer.convertIdToToken(id) == marker,
    tokenizer.encode(text: marker, addSpecialTokens: false) == [id],
    tokenizer.decode(tokenIds: [id], skipSpecialTokens: false) == marker
  else { throw ModelFactoryError.invalidConfiguration("DOTS-OCR requires a unique image token.") }
  return id
}

// MARK: - DotsOcrProcessor

struct DotsOcrProcessor: UserInputProcessor {
  let config: DotsOcrProcessorConfiguration
  let tokenizer: any Tokenizer
  private(set) var imageToken = defaultImageToken

  mutating func resolveImageToken(in directory: URL) throws {
    let url = directory.appendingPathComponent("tokenizer_config.json")
    guard FileManager.default.fileExists(atPath: url.path) else { return }
    struct Settings: Decodable {
      let imageToken: JSONValue?
      let modelSpecificSpecialTokens: [String: JSONValue]?
      let extraSpecialTokens: JSONValue?

      enum CodingKeys: String, CodingKey {
        case imageToken = "image_token"
        case modelSpecificSpecialTokens = "model_specific_special_tokens"
        case extraSpecialTokens = "extra_special_tokens"
      }
    }
    let settings = try JSONDecoder.json5().decode(Settings.self, from: Data(contentsOf: url))
    var marker = settings.modelSpecificSpecialTokens?["image_token"] ?? settings.imageToken
    if marker == nil, case .object(let extras) = settings.extraSpecialTokens {
      marker = extras["image_token"]
    }
    guard let marker else { return }
    if case .string(let name) = marker {
      imageToken = name
    } else if case .object(let added) = marker, case .string(let name) = added["content"] {
      imageToken = name
    } else {
      throw ModelFactoryError.invalidConfiguration("Check image_token in tokenizer_config.json.")
    }
  }

  init(_ config: DotsOcrProcessorConfiguration, tokenizer: any Tokenizer) {
    self.config = config
    self.tokenizer = tokenizer
  }

  func prepare(input: UserInput) throws -> LMInput {
    guard input.videos.isEmpty, input.audios.isEmpty else {
      throw VLMError.processing("DOTS-OCR accepts images and text.")
    }
    let messages = GlmOcrProcessor.recognitionMessages(
      for: input,
      tokenizer: tokenizer,
      imageOnlyPrompt: "Convert this page to clean Markdown while preserving reading order.")
    let tokens = try tokenizer.applyChatTemplate(
      messages: messages,
      tools: input.tools,
      additionalContext: input.additionalContext)
    let marker = try imageMarker(
      imageToken,
      using: tokenizer)
    guard tokens.count(where: { $0 == marker }) == input.images.count else {
      throw VLMError.processing("The template must emit one DOTS-OCR placeholder per image.")
    }
    guard !input.images.isEmpty else { return LMInput(tokens: MLXArray(tokens)) }

    let processor = Qwen3VLProcessor(
      config.image,
      tokenizer: tokenizer)
    let patches = try input.images.map { image in
      try Task.checkCancellation()
      let page = MediaProcessing.apply(
        try image.asCIImage(),
        processing: input.processing)
      guard let height = Int(exactly: page.extent.height.rounded(.towardZero)),
        let width = Int(exactly: page.extent.width.rounded(.towardZero))
      else { throw VLMError.imageProcessingFailure("Invalid DOTS-OCR image extent.") }
      let size = try config.targetSize(
        height: height,
        width: width,
        processing: input.processing)
      return try processor.imagePatches(
        [page],
        targetSize: CGSize(
          width: size.1,
          height: size.0))
    }
    let frames = patches.map(\.1)
    let divisor = config.image.mergeSize * config.image.mergeSize
    var expanded = [Int]()
    var index = 0
    for token in tokens {
      if token == marker {
        expanded.append(contentsOf: repeatElement(marker, count: frames[index].product / divisor))
        index += 1
      } else {
        expanded.append(token)
      }
    }
    return LMInput(
      text: .init(tokens: MLXArray(expanded, [1, expanded.count])),
      image: .init(pixels: concatenated(patches.map(\.0), axis: 0), frames: frames))
  }
}

// MARK: - DotsOcrLanguage

private final class DotsOcrLanguage: Module {
  let model: RotaryTextDecoder
  @ModuleInfo(key: "lm_head") var lmHead: Linear?

  init(_ config: DotsOcrConfiguration) {
    let text = config.text
    let head = text.width / text.heads
    model = RotaryTextDecoder(
      RotaryAttentionLayout(
        hiddenSize: text.width,
        heads: text.heads,
        keyValueHeads: text.kvHeads,
        headDimension: head,
        bias: text.bias),
      vocabulary: config.vocabularySize,
      epsilon: text.eps,
      rope: RoPE(
        dimensions: head,
        traditional: text.traditional,
        base: text.theta,
        scale: text.positionScale),
      mlps: (0..<text.layers).map { _ in
        GatedMLP(dimensions: text.width, hiddenDimensions: text.intermediate)
      })
    if !config.tied {
      _lmHead.wrappedValue = Linear(text.width, config.vocabularySize, bias: false)
    }
  }

  func scores(_ hidden: MLXArray) -> MLXArray {
    lmHead?(hidden) ?? model.embedding.asLinear(hidden)
  }

  func prefill(_ embeddings: MLXArray, cache: [KVCache]?) -> MLXArray {
    let hidden = model(embeddings, cache: cache)
    return scores(NextTokenProjection.rows(hidden, projection: lmHead ?? model.embedding))
  }
}

// MARK: - DotsOcr

final class DotsOcr: Module, VLMProcessorConfiguring, RecognitionModel, KVCacheDimensionProvider,
  PreparedInputSplitting,
  InputOnlyEmbeddingsProviding
{
  @ModuleInfo(key: "vision_tower") private var tower: DotsVision
  @ModuleInfo(key: "language_model") private var language: DotsOcrLanguage

  let config: DotsOcrConfiguration
  var vocabularySize: Int { config.vocabularySize }
  var kvHeads: [Int] { Array(repeating: config.text.kvHeads, count: config.text.layers) }
  var kvCacheStart: KVCacheStart { .compressed(headDim: config.text.width / config.text.heads) }
  var loraLayers: [Module] { language.model.layers }
  var inputOnlyEmbeddings: [Embedding] {
    language.lmHead == nil ? [] : [language.model.embedding]
  }

  init(_ config: DotsOcrConfiguration) {
    self.config = config
    _tower.wrappedValue = DotsVision(config.vision)
    _language.wrappedValue = DotsOcrLanguage(config)
  }

  func configuredProcessor(
    _ processor: any UserInputProcessor,
    in _: URL,
    tokenizerDirectory: URL
  ) throws -> any UserInputProcessor {
    guard var page = processor as? DotsOcrProcessor else {
      throw ModelFactoryError.invalidConfiguration("DOTS-OCR requires DotsVLProcessor.")
    }
    try config.validate(processor: page.config)
    try page.resolveImageToken(in: tokenizerDirectory)
    guard try imageMarker(page.imageToken, using: page.tokenizer) == config.imageTokenId else {
      throw ModelFactoryError.invalidConfiguration(
        "DOTS-OCR image_token_id differs from the tokenizer.")
    }
    return page
  }

  private func features(_ image: LMInput.ProcessedImage, placeholders: Int) throws -> MLXArray {
    let vision = config.vision
    let pixels = image.pixels
    let patchWidth = DotsLayout.channels * vision.temporal * vision.patch * vision.patch
    guard let frames = image.frames, !frames.isEmpty, pixels.ndim == DotsLayout.matrixRank,
      pixels.dim(1) == patchWidth
    else {
      throw VLMError.processing("Provide a DOTS-OCR patch grid for each image.")
    }
    var remaining = pixels.dim(0)
    for frame in frames {
      guard frame.t == 1, frame.h > 0, frame.w > 0, frame.h.isMultiple(of: vision.merge),
        frame.w.isMultiple(of: vision.merge), frame.h <= remaining / frame.w
      else { throw VLMError.processing("Invalid DOTS-OCR image grid.") }
      remaining -= frame.h * frame.w
    }
    guard remaining == 0, pixels.dim(0) / (vision.merge * vision.merge) == placeholders else {
      throw VLMError.processing("DOTS-OCR image features must match the expanded placeholders.")
    }
    return try tower(pixels, frames: frames)
  }

  func prepare(
    _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    try Task.checkCancellation()
    let tokens = input.text.tokens
    guard input.video == nil, input.audio == nil, input.text.masksNothing,
      tokens.ndim == 1 || (tokens.ndim == DotsLayout.matrixRank && tokens.dim(0) == 1),
      tokens.dim(-1) > 0, tokens.dtype.isInteger,
      cache.isEmpty || cache.count == kvHeads.count
    else { throw VLMError.processing("Use a single unpadded text or image prompt for DOTS-OCR.") }
    let count = tokens.dim(-1)
    let ids = tokens.reshaped(1, count)
    let values = ids.asArray(Int.self)
    guard values.allSatisfy({ (0..<vocabularySize).contains($0) }) else {
      throw VLMError.processing("The DOTS-OCR prompt contains a token outside the vocabulary.")
    }
    let markers = values.count { $0 == config.imageTokenId }
    var embeddings = language.model.embedding(ids)
    if let image = input.image {
      let visual = try features(image, placeholders: markers)
      embeddings = QwenVL.mergeInputIdsWithImageFeatures(
        inputIds: ids,
        inputEmbeds: embeddings,
        imageFeatures: visual.asType(embeddings.dtype),
        imageTokenId: config.imageTokenId,
        videoTokenId: config.imageTokenId)
    } else if markers > 0 {
      throw VLMError.processing("Supply the images for the DOTS-OCR prompt.")
    }
    var processed = 0
    if !cache.isEmpty {
      processed = try prefill.forEachChunk(total: count) { range in
        _ = language.prefill(embeddings[0..., range, 0...], cache: cache)
        asyncEval(cache)
      }
      if processed > 0 { eval(cache) }
    }
    try Task.checkCancellation()
    let logits = language.prefill(
      embeddings[0..., processed..., 0...], cache: cache.isEmpty ? nil : cache)
    prefill.progress?(count, count)
    return .logits(LMOutput(logits: logits))
  }

  func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    language.scores(language.model(language.model.embedding(inputs), cache: cache))
  }

  func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int) -> LMInput? {
    QwenVL.splitPreparedInput(
      input,
      droppingFirst: prefixTokenCount,
      imageTokenId: config.imageTokenId,
      videoTokenId: nil,
      mergeSize: config.vision.merge)
  }

  func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    let rules: [CheckpointNameMapping.Rule] = [
      .replacePrefix("model.vision_tower", with: "vision_tower"),
      .replacePrefix("model", with: "language_model.model"),
      .replacePrefix("language_model.model.lm_head", with: "language_model.lm_head"),
      .replacePrefix("lm_head", with: "language_model.lm_head"),
      .excludeModule("position_ids"),
      .excludeModule("rotary_emb"),
    ]
    var prepared = try checkpoint.mapNames(using: .init(rules))
    let key = "vision_tower.patch_embed.patchifier.proj.weight"
    if let weight = prepared.weights[key] {
      let channelAxis = 3
      let heightAxis = 2
      let width = config.vision.width
      let patch = config.vision.patch
      if weight.shape != [width, patch, patch, DotsLayout.channels] {
        guard weight.shape == [width, DotsLayout.channels, patch, patch] else {
          throw ModelFactoryError.invalidConfiguration("Invalid DOTS-OCR Conv2d weight shape.")
        }
        prepared.weights[key] = weight.transposed(0, heightAxis, channelAxis, 1)
      }
    }
    // DOTS uses the embedding table only when a tied checkpoint omits its output head.
    if config.tied {
      let explicit = prepared.weights["language_model.lm_head.weight"] != nil
      let hasHead = language.lmHead != nil
      if explicit != hasHead {
        let head: ModuleChildren =
          explicit
          ? .init(values: [
            "lm_head": .value(Linear(config.vision.output, vocabularySize, bias: false))
          ])
          : .init(values: ["lm_head": .none])
        try language.update(modules: head, verify: .noUnusedKeys)
      }
    }
    return prepared
  }
}
