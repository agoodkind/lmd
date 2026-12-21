//
//  Qwen4MoE.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

private let ropeDelta = LMOutput.Key<MLXArray>("qwen4_moe.ropeDeltas")

// MARK: - Qwen4Language

private protocol Qwen4Language: LLMModel {
  func embedTokens(_ ids: MLXArray) -> MLXArray
  func multimodalLogits(
    ids: MLXArray,
    embeddings: MLXArray,
    rotation: (MLXArray, MLXArray),
    cache: [KVCache]?,
    lastTokenOnly: Bool
  ) -> MLXArray
}

// MARK: - Qwen4MoEModel

extension Qwen4MoEModel: Qwen4Language {}

// MARK: - Qwen4ExpModel

extension Qwen4ExpModel: Qwen4Language {}

// MARK: - Qwen4VisionRope

private struct Qwen4VisionRope: Decodable {
  let interleaved: CheckpointFlag?
  let type: String?
  let ropeTheta: Double
  let partialRotaryFactor: Double
  let mropeSection: [Int]

  enum CodingKeys: String, CodingKey {
    case interleaved = "mrope_interleaved"
    case type = "rope_type"
    case ropeTheta = "rope_theta"
    case partialRotaryFactor = "partial_rotary_factor"
    case mropeSection = "mrope_section"
  }
}

// MARK: - Qwen4VisionText

private struct Qwen4VisionText: Decodable {
  let headDim: Int
  let hiddenSize: Int
  let modelType: String?
  let vocabSize: Int
  let attentionBias: CheckpointFlag?
  let normTopK: CheckpointFlag?
  let rope: Qwen4VisionRope

  enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case vocabSize = "vocab_size"
    case attentionBias = "attention_bias"
    case normTopK = "norm_topk_prob"
    case headDim = "head_dim"
    case hiddenSize = "hidden_size"
    case rope = "rope_parameters"
  }
}

// MARK: - Qwen4VisionConfiguration

private struct Qwen4VisionConfiguration: Decodable {
  let text: Qwen4VisionText
  let vision: Qwen3VLConfiguration.VisionConfiguration
  let image: Int
  let video: Int
  let start: Int
  let end: Int?
  let modelType: String
  let architectures: [String]?
  let languageOnly: CheckpointFlag?

  enum CodingKeys: String, CodingKey {
    case architectures
    case modelType = "model_type"
    case languageOnly = "language_model_only"
    case end = "vision_end_token_id"
    case text = "text_config"
    case vision = "vision_config"
    case image = "image_token_id"
    case video = "video_token_id"
    case start = "vision_start_token_id"
  }
}

// MARK: - Qwen4MoE

public final class Qwen4MoE: Module, VLMProcessorConfiguring, PreparedInputSplitting {
  private enum Layout {
    static let mediaTokens = 4
    static let axes = 3
    static let rotaryPairs = 2
    static let patchRank = 5
    static let matrixRank = 2
    static let channels = 3
    static let rotaryMultiple = 4
    static let merge = 2
    static let temporalPatch = 2
    static let widthIndex = 2
  }

  private let config: Qwen4VisionConfiguration
  @ModuleInfo(key: "language_model") private var language: any Qwen4Language
  @ModuleInfo(key: "vision_tower") private var vision: Qwen3VLVision.VisionModel
  private let rotary: Qwen3VLLanguage.RotaryEmbedding

  private static func flashNext(_ data: Data, config: Qwen4VisionConfiguration) throws
    -> Qwen4ExpConfiguration
  {
    let tower = config.vision
    let text = config.text
    let params = text.rope
    guard config.architectures == ["Qwen4ExpForConditionalGeneration"],
      config.modelType == "qwen4_exp", config.languageOnly?.value != true,
      text.modelType == "qwen4_exp_text", tower.modelType == "qwen4_exp",
      text.attentionBias?.value != true, text.normTopK?.value != false,
      let end = config.end,
      Set([config.image, config.video, config.start, end]).count == Layout.mediaTokens,
      [config.image, config.video, config.start, end].allSatisfy({ $0 >= 0 && $0 < text.vocabSize })
    else {
      throw VLMError.processing("Select a Flash-Next vision checkpoint with distinct media tokens.")
    }
    let textConfig = try Qwen4ExpConfiguration.visionText(data)
    let side = Double(tower.numPositionEmbeddings).squareRoot()
    let sections = params.mropeSection
    let half = Int(Float(text.headDim) * Float(params.partialRotaryFactor)) / Layout.rotaryPairs
    guard tower.outHiddenSize == text.hiddenSize, tower.hiddenSize > 0,
      tower.numHeads > 0, tower.hiddenSize.isMultiple(of: tower.numHeads),
      (tower.hiddenSize / tower.numHeads).isMultiple(of: Layout.rotaryMultiple),
      tower.depth > 0, tower.intermediateSize > 0, tower.inChannels == Layout.channels,
      tower.patchSize > 0, tower.temporalPatchSize == Layout.temporalPatch,
      tower.spatialMergeSize == Layout.merge,
      tower.hiddenAct == "gelu_pytorch_tanh", tower.deepstackVisualIndexes.isEmpty,
      side > 0, side.rounded() == side, params.interleaved?.value != false,
      params.type == nil || params.type == "default",
      sections.count == Layout.axes, sections.allSatisfy({ $0 > 0 && $0 <= half }),
      sections.reduce(0, +) == half, sections[1] <= (half + 1) / Layout.axes,
      sections[Layout.widthIndex] <= half / Layout.axes
    else { throw VLMError.processing("Invalid Flash-Next vision dimensions or rotary sections.") }
    return textConfig
  }

  public static func validateFlashNext(configuration: Data, processor: Data) throws {
    let decoder = JSONDecoder.json5()
    let parsed = try decoder.decode(Qwen4VisionConfiguration.self, from: configuration)
    _ = try flashNext(configuration, config: parsed)
    let name = try decoder.decode(BaseProcessorConfiguration.self, from: processor).processorClass
    let settings = try decoder.decode(Qwen3VLProcessorConfiguration.self, from: processor)
    try validateProcessor(settings, name: name, config: parsed)
  }

  public func configuredProcessor(
    _ processor: any UserInputProcessor,
    in _: URL,
    tokenizerDirectory _: URL
  ) throws -> any UserInputProcessor {
    guard let input = processor as? Qwen4VLProcessor else {
      throw VLMError.processing("Select the Qwen4 vision processor.")
    }
    if config.modelType == "qwen4_exp" {
      try Self.validateProcessor(input.settings, name: input.declaredType, config: config)
    }
    return input
  }

  private static func validateProcessor(
    _ settings: Qwen3VLProcessorConfiguration,
    name: String?,
    config: Qwen4VisionConfiguration
  ) throws {
    guard let name, ["Qwen3VLProcessor", "Qwen4VLProcessor"].contains(name),
      settings.imageProcessorType == "Qwen2VLImageProcessorFast",
      settings.patchSize == config.vision.patchSize,
      settings.mergeSize == config.vision.spatialMergeSize,
      settings.temporalPatchSize == config.vision.temporalPatchSize,
      settings.imageMean.count == Layout.channels, settings.imageMean.allSatisfy(\.isFinite),
      settings.imageStd.count == Layout.channels,
      settings.imageStd.allSatisfy({ $0.isFinite && $0 > 0 }),
      settings.minPixels > 0, settings.maxPixels >= settings.minPixels
    else {
      throw VLMError.processing("The image processor does not match the Flash-Next vision tower.")
    }
  }

  public func validate(tokenizer: any Tokenizer) throws {
    guard language is Qwen4ExpModel, let end = config.end else { return }
    guard tokenizer.convertTokenToId("<|vision_start|>") == config.start,
      tokenizer.convertTokenToId("<|vision_end|>") == end,
      tokenizer.convertTokenToId("<|image_pad|>") == config.image,
      tokenizer.convertTokenToId("<|video_pad|>") == config.video
    else { throw VLMError.processing("The Flash-Next tokenizer has incompatible media tokens.") }
  }

  static func loadGGUF(_ checkpoint: GGUFVisionCheckpoint) throws -> Qwen4MoE {
    let model = try makeModel(checkpoint.configuration)
    try checkpoint.loadLanguage(into: model.language)
    try checkpoint.projector.load(into: model.vision)
    return model
  }

  static func makeModel(_ data: Data) throws -> Qwen4MoE {
    let parsed = try JSONDecoder.json5().decode(Qwen4VisionConfiguration.self, from: data)
    let params = parsed.text.rope
    if parsed.modelType == "qwen4_exp" {
      let decoderModel = try Qwen4ExpModel(flashNext(data, config: parsed))
      let width = Int(Float(parsed.text.headDim) * Float(params.partialRotaryFactor))
      return Qwen4MoE(parsed, language: decoderModel, rotaryDim: width)
    }
    let dim = Int(Double(parsed.text.headDim) * params.partialRotaryFactor)
    guard parsed.vision.outHiddenSize == parsed.text.hiddenSize,
      parsed.vision.deepstackVisualIndexes.isEmpty, parsed.vision.spatialMergeSize > 0,
      params.mropeSection.count == Layout.axes,
      params.mropeSection.reduce(0, +) == dim / Layout.rotaryPairs,
      let decoderModel = try Qwen4MoEModel.create(data) as? Qwen4MoEModel
    else {
      throw VLMError.processing("Qwen4 vision and text dimensions do not match.")
    }
    return Qwen4MoE(parsed, language: decoderModel, rotaryDim: dim)
  }

  private init(_ config: Qwen4VisionConfiguration, language: any Qwen4Language, rotaryDim: Int) {
    self.config = config
    _language.wrappedValue = language
    _vision.wrappedValue = Qwen3VLVision.VisionModel(config.vision)
    rotary = Qwen3VLLanguage.RotaryEmbedding(
      headDim: rotaryDim,
      base: config.text.rope.ropeTheta,
      ropeScaling: .init(mropeInterleaved: true, mropeSection: config.text.rope.mropeSection))
  }

  public var loraLayers: [Module] { language.loraLayers }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    if let flash = language as? Qwen4ExpModel {
      return try flash.makeCache(parameters: parameters, vision: true)
    }
    return try language.newCache(parameters: parameters)
  }

  private func offset(_ cache: [KVCache]?) -> Int {
    // Flash-Next's recurrent cache tracks padding. Only attention tracks token positions.
    if language is Qwen4ExpModel {
      guard let layer = cache?.first(where: { $0 is CacheList }) as? CacheList else { return 0 }
      return layer[0].offset
    }
    return cache?.first?.offset ?? 0
  }

  public var excludedCheckpointNamespaces: [String] {
    language is Qwen4ExpModel ? ["mtp", "model.mtp", "language_model.model.mtp"] : []
  }

  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    guard let flash = language as? Qwen4ExpModel else {
      var result = checkpoint
      result.weights = try sanitize(weights: checkpoint.weights)
      return result
    }
    var result = try flash.prepareCheckpoint(checkpoint, retainingVision: true)
    guard let patch = result.weights["vision_tower.patch_embed.proj.weight"],
      patch.ndim == Layout.patchRank,
      patch.dim(1) == config.vision.inChannels || patch.dim(-1) == config.vision.inChannels
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Missing or invalid Flash-Next patch projection.")
    }
    result.weights = Qwen3VLVision.VisionModel.sanitize(
      weights: result.weights, config: config.vision)
    return result
  }

  public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
    if language is Qwen4ExpModel {
      return try prepareCheckpoint(.init(weights: weights)).weights
    }
    let text = try language.sanitize(weights: weights)
    var result = Dictionary(
      uniqueKeysWithValues: text.map { ("language_model." + $0.key, $0.value) })
    let prefixes = ["model.visual.", "model.vision_tower.", "vision_tower.", "visual."]
    for (key, value) in weights {
      if let prefix = prefixes.first(where: { key.hasPrefix($0) }) {
        result["vision_tower." + key.dropFirst(prefix.count)] = value
      }
    }
    return Qwen3VLVision.VisionModel.sanitize(weights: result, config: config.vision)
  }

}

// MARK: - Qwen4MoE

extension Qwen4MoE {
  private func mergedEmbeddings(_ input: LMInput, ids: MLXArray) throws -> MLXArray {
    let values = ids.asArray(Int.self)
    var embeddings = language.embedTokens(ids)
    try merge(
      input.image?.pixels,
      frames: input.image?.frames,
      token: config.image,
      ids: values,
      embeddings: &embeddings)
    try merge(
      input.video?.pixels,
      frames: input.video?.frames,
      token: config.video,
      ids: values,
      embeddings: &embeddings)
    return embeddings
  }

  private func merge(
    _ pixels: MLXArray?,
    frames: [THW]?,
    token: Int,
    ids: [Int],
    embeddings: inout MLXArray
  ) throws {
    let slots = ids.indices.filter { ids[$0] == token }
    guard let pixels, let frames, !frames.isEmpty else {
      guard slots.isEmpty else {
        throw VLMError.processing("Qwen4 media input lacks pixel data or frame dimensions.")
      }
      return
    }
    let mergeSize = config.vision.spatialMergeSize
    let patchWidth =
      config.vision.patchSize * config.vision.patchSize
      * config.vision.temporalPatchSize * config.vision.inChannels
    let rows = frames.reduce(0) { $0 + $1.product }
    guard
      frames.allSatisfy({ frame in
        frame.t > 0 && frame.h > 0 && frame.w > 0 && frame.h.isMultiple(of: mergeSize)
          && frame.w.isMultiple(of: mergeSize)
      }),
      pixels.shape == [rows, patchWidth], slots.count == rows / (mergeSize * mergeSize)
    else {
      throw VLMError.processing(
        "Qwen4 media patch dimensions or token count do not match the grid.")
    }
    let typed = pixels.asType(vision.inputDType)
    let features = vision(typed, gridTHW: frames).0.asType(embeddings.dtype)
    embeddings[0, MLXArray(slots), 0...] = features
  }

  private func forward(
    ids: MLXArray,
    embeddings: MLXArray,
    positions: MLXArray,
    cache: [KVCache]?,
    lastTokenOnly: Bool
  ) -> MLXArray {
    let rotation = rotary(positionIds: positions, dtype: embeddings.dtype)
    return language.multimodalLogits(
      ids: ids,
      embeddings: embeddings,
      rotation: rotation,
      cache: cache,
      lastTokenOnly: lastTokenOnly)
  }

  public func prepare(
    _ input: LMInput,
    cache: [KVCache],
    state: LMOutput.State?,
    prefill: PrefillParameters
  ) throws -> PrepareResult {
    let tokens = input.text.tokens
    let ids = tokens.ndim == 1 ? tokens[.newAxis] : tokens
    guard ids.ndim == Layout.matrixRank, ids.dim(0) == 1, ids.dim(1) > 0 else {
      throw VLMError.processing("Qwen4 vision requires one nonempty token sequence.")
    }
    let offset = offset(cache)
    let start = try QwenVL.continuationAnchor(
      model: "Qwen4MoE",
      key: ropeDelta,
      cacheOffset: offset,
      batchSize: 1,
      state: state)
    let imageGrid = input.image?.frames
    let videoGrid = input.video?.frames
    let embeddings = try mergedEmbeddings(input, ids: ids)
    // Each video timestamp starts a new temporal grid in the language model.
    let slices = videoGrid?.flatMap { Array(repeating: THW(1, $0.h, $0.w), count: $0.t) }
    let (positions, deltas) = Qwen3VLLanguage.getRopeIndex(
      inputIds: ids,
      imageGridTHW: imageGrid,
      videoGridTHW: slices,
      spatialMergeSize: config.vision.spatialMergeSize,
      imageTokenId: config.image,
      videoTokenId: config.video,
      visionStartTokenId: config.start,
      attentionMask: input.text.mask,
      positionOffset: start)
    let total = ids.dim(1)
    let active = cache.isEmpty ? nil : cache
    func chunk(_ range: Range<Int>) -> MLXArray {
      forward(
        ids: ids[0..., range],
        embeddings: embeddings[0..., range],
        positions: positions[0..., 0..., range],
        cache: active,
        lastTokenOnly: true)
    }
    var processed = 0
    if let active {
      processed = try prefill.forEachChunk(total: total) { range in
        _ = chunk(range)
        asyncEval(active)
      }
    }
    let logits = chunk(processed..<total)
    prefill.progress?(total, total)
    let next = QwenVL.continuationResumeState(
      ropeDeltas: deltas, cacheOffset: offset, key: ropeDelta)
    return .logits(
      LMOutput(
        logits: logits,
        state: next))
  }

  public func callAsFunction(
    _ input: LMInput.Text,
    cache: [KVCache]?,
    state: LMOutput.State?
  )
    -> LMOutput
  {
    let ids = input.tokens.ndim == 1 ? input.tokens[.newAxis] : input.tokens
    let offset = offset(cache)
    precondition(
      offset == 0 || state?[ropeDelta] != nil, "Qwen4 needs the saved media position delta.")
    let delta = state?[ropeDelta] ?? MLXArray([0])
    let positions = MLXArray(offset..<(offset + ids.dim(1)))[.newAxis] + delta.reshaped(-1, 1)
    let logits = forward(
      ids: ids,
      embeddings: language.embedTokens(ids),
      positions: positions,
      cache: cache,
      lastTokenOnly: false)
    var next = state ?? LMOutput.State()
    next[ropeDelta] = delta
    return LMOutput(
      logits: logits,
      state: next)
  }

  public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
    -> LMInput?
  {
    QwenVL.splitPreparedInput(
      input,
      droppingFirst: prefixTokenCount,
      imageTokenId: config.image,
      videoTokenId: config.video,
      mergeSize: config.vision.spatialMergeSize)
  }
}
