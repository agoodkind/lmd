//
//  DeepseekOCR2.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

// MARK: - DeepseekOCR2Processor

struct DeepseekOCR2Processor: UserInputProcessor {
  let settings: DeepseekOCRProcessorConfiguration
  private let tokenizer: any Tokenizer
  var checkpoint: DeepseekOCR2VisionConfiguration?

  init(_ settings: DeepseekOCRProcessorConfiguration, tokenizer: any Tokenizer) {
    self.settings = settings
    self.tokenizer = tokenizer
  }

  mutating func bind(_ configuration: DeepseekOCR2VisionConfiguration) throws {
    try configuration.validate(processor: settings)
    guard
      try deepseekOCRMarker(using: tokenizer, model: "DeepSeek-OCR-2") == configuration.imageTokenID
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Match the DeepSeek-OCR-2 processor and checkpoint.")
    }
    checkpoint = configuration
  }

  func prepare(input: UserInput) throws -> LMInput {
    try Task.checkCancellation()
    guard let checkpoint, input.images.count == 1, input.videos.isEmpty, input.audios.isEmpty,
      input.tools?.isEmpty != false
    else {
      throw VLMError.processing("Provide one DeepSeek-OCR-2 page without tools, audio or video.")
    }
    let prompt = try deepseekOCRPrompt(input, tokenizer: tokenizer, model: "DeepSeek-OCR-2")
    let suffix = tokenizer.encode(text: "\n" + prompt, addSpecialTokens: false)
    let marker = checkpoint.imageTokenID
    guard !prompt.contains("<image>"), !suffix.contains(marker), !suffix.isEmpty,
      suffix.allSatisfy({ (0..<checkpoint.text.vocabulary).contains($0) })
    else {
      throw VLMError.processing("Check the DeepSeek-OCR-2 prompt length and image marker.")
    }
    let page = try DeepseekOCR2GlobalPage.prepare(
      input.images[0].asCIImage(), configuration: checkpoint)
    let slots = try checkpoint.slotCount(for: page)
    guard suffix.count <= checkpoint.text.context - slots - 1 else {
      throw VLMError.processing(
        "The DeepSeek-OCR-2 image and prompt exceed the checkpoint context.")
    }
    let ids = [0] + Array(repeating: marker, count: slots) + suffix
    return LMInput(
      text: .init(tokens: MLXArray(ids, [1, ids.count])),
      image: page)
  }
}

// MARK: - DeepseekOCR2

final class DeepseekOCR2: Module, RecognitionModel, KVCacheDimensionProvider,
  InputOnlyEmbeddingsProviding
{
  let configuration: DeepseekOCR2VisionConfiguration
  @ModuleInfo(key: "page_encoder") private var pageEncoder: DeepseekOCR2PageEncoder
  @ModuleInfo(key: "language_model") private var languageModel: DeepseekOCRDecoder

  var vocabularySize: Int { configuration.text.vocabulary }
  var kvHeads: [Int] {
    Array(repeating: configuration.text.heads, count: configuration.text.layers)
  }
  var kvCacheStart: KVCacheStart { .compressed(headDim: configuration.text.headDim) }
  var loraLayers: [Module] { languageModel.model.loraLayers }
  var inputOnlyEmbeddings: [Embedding] { [languageModel.model.embedding] }

  init(_ config: DeepseekOCR2VisionConfiguration) {
    configuration = config
    _pageEncoder.wrappedValue = DeepseekOCR2PageEncoder(config)
    _languageModel.wrappedValue = DeepseekOCRDecoder(config.text)
  }

  static func isDeclaration(_ data: Data) throws -> Bool {
    struct Declaration: Decodable { let architectures: [String]? }
    return try JSONDecoder.json5().decode(Declaration.self, from: data).architectures
      == ["DeepseekOCR2ForCausalLM"]
  }

  func validate(tokenizer: any Tokenizer) throws {
    guard
      try deepseekOCRMarker(using: tokenizer, model: "DeepSeek-OCR-2")
        == configuration.imageTokenID,
      let bos = tokenizer.bosToken, tokenizer.convertTokenToId(bos) == 0, tokenizer.eosTokenId == 1
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the DeepSeek-OCR-2 image, BOS and EOS token IDs.")
    }
  }

  func inputEmbeddings(_ input: LMInput) throws -> MLXArray {
    let ids = input.text.tokens
    let side = configuration.gridSide
    guard let image = input.image, input.video == nil, input.audio == nil, input.text.masksNothing,
      ids.ndim == OCRShape.tokenRank, ids.dim(0) == 1, ids.dtype.isInteger,
      ids.size <= configuration.text.context,
      let frames = image.frames, frames.count == 1, frames[0].t == 1,
      frames[0].h == side, frames[0].w == side
    else {
      throw VLMError.processing("Check the DeepSeek-OCR-2 page dimensions and context length.")
    }
    let slots = try configuration.slotCount(for: image)
    let tokens = ids.asArray(Int.self)
    let marker = configuration.imageTokenID
    guard tokens.count > slots + 1, tokens[0] == 0,
      tokens.allSatisfy({ (0..<vocabularySize).contains($0) }),
      tokens[1...slots].allSatisfy({ $0 == marker }),
      !tokens.dropFirst(1 + slots).contains(marker)
    else {
      throw VLMError.processing("The image positions do not match the DeepSeek-OCR-2 feature grid.")
    }
    let text = languageModel.model.embedding(ids)
    let page = try pageEncoder(image).asType(text.dtype).expandedDimensions(axis: 0)
    return concatenated([text[0..., ..<1, 0...], page, text[0..., (slots + 1)..., 0...]], axis: 1)
  }

  func prepare(
    _ input: LMInput,
    cache: [any KVCache],
    state _: LMOutput.State?,
    prefill: PrefillParameters
  ) throws -> PrepareResult {
    try Task.checkCancellation()
    guard cache.isEmpty || (cache.count == kvHeads.count && cache.allSatisfy({ $0.offset == 0 }))
    else {
      throw VLMError.processing("Start the DeepSeek-OCR-2 page with an empty cache.")
    }
    return try languageModel.prefill(inputEmbeddings(input), cache: cache, parameters: prefill)
  }

  func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    languageModel(inputs, cache: cache)
  }
}

// MARK: - DeepseekOCR2

extension DeepseekOCR2 {
  private static func checkpointName(_ source: String) -> String? {
    if source.hasSuffix(".rotary_emb.inv_freq") { return nil }
    let qwen = "model.qwen2_model.model.model."
    let queries = "model.qwen2_model.query_"
    let vision = "vision_model.qwen2_encoder."
    if source.hasPrefix(qwen) {
      return "page_encoder." + vision + source.dropFirst(qwen.count)
    }
    if source.hasPrefix(queries), source.hasSuffix(".weight") {
      let query = source.dropFirst("model.qwen2_model.".count).dropLast(".weight".count)
      return "page_encoder." + vision + query
    }
    if source == "model.view_seperator" || source == "model.view_separator" {
      return "page_encoder.view_separator"
    }
    let imagePrefixes = ["sam_model.", "vision_model.", "projector.", "view_separator"]
    if imagePrefixes.contains(where: source.hasPrefix) {
      return "page_encoder." + source
    }
    let rawVision = ["model.sam_model.", "model.projector."]
    if rawVision.contains(where: source.hasPrefix) {
      return "page_encoder." + source.dropFirst("model.".count)
    }
    let rawLanguage = ["model.layers.", "model.embed_tokens.", "model.norm.", "lm_head."]
    if rawLanguage.contains(where: source.hasPrefix) {
      return "language_model." + source
    }
    return source
  }

  func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    guard checkpoint.perLayerQuantization == nil else {
      throw ModelFactoryError.invalidConfiguration("Select floating-point DeepSeek-OCR-2 weights.")
    }
    var prepared = try checkpoint.mapNames(Self.checkpointName)
    let expected = Dictionary(
      uniqueKeysWithValues: parameters().flattened().map { ($0.0, $0.1.shape) })
    try DeepseekOCRDecoder.stackExperts(
      in: &prepared, expected: expected, config: configuration.text, model: "DeepSeek-OCR-2")
    for (name, shape) in expected {
      guard var value = prepared.weights[name],
        [.float16, .bfloat16, .float32].contains(value.dtype)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing or invalid DeepSeek-OCR-2 tensor \(name).")
      }
      if shape.count == OCRShape.imageRank, value.ndim == OCRShape.imageRank,
        name.hasPrefix("page_encoder.sam_model."),
        name.hasSuffix(".weight")
      {
        let original = "model." + name.dropFirst("page_encoder.".count)
        if checkpoint.weights[original] != nil || value.shape != shape {
          value = value.transposed(axes: OCRShape.channelsLast)
          prepared.weights[name] = value
        }
      }
      guard value.shape == shape else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the dimensions of DeepSeek-OCR-2 tensor \(name).")
      }
    }
    if let extra = prepared.weights.keys.first(where: { expected[$0] == nil }) {
      throw ModelFactoryError.invalidConfiguration("Unexpected DeepSeek-OCR-2 tensor \(extra).")
    }
    return prepared
  }
}
