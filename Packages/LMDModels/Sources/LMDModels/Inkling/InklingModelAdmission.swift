//
//  InklingModelAdmission.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXVLM

private let nvfp4GroupSize = 16
private let rgbChannels = 3
private let defaultMinimum: Double = -7
private let defaultMaximum: Double = 2

struct InklingCheckpointConfiguration: Decodable {
  static let modelTypes: Set<String> = ["inkling", "inkling_mm_model"]
  let text: InklingTextConfiguration
  let vision: InklingVisionConfiguration
  let audio: InklingAudioConfiguration
  let imageToken: Int
  let audioToken: Int
  let modelOpt: Bool

  private struct ModelOptMetadata: Decodable {
    let method: String?
    let algorithm: String?

    enum CodingKeys: String, CodingKey {
      case method = "quant_method"
      case algorithm = "quant_algo"
    }
  }

  private struct ExportText: Decodable {
    let numHiddenLayers: Int
    let localLayerIds: [Int]
    let denseMlpIdx: Int
    let modelMaxLength: Int
  }

  private struct ExportMetadata: Decodable {
    struct Quantization: Decodable {
      let quantAlgo: String
      let groupSize: Int
      let kvCacheQuantAlgo: String?
    }

    let quantization: Quantization
  }

  private struct MediaTokenDeclarations: Decodable {
    struct Token: Decodable {
      let id: Int?
      let content: String
      let special: JSONValue?
    }

    let addedTokensDecoder: [String: Token]?

    func id(for marker: String) throws -> Int {
      let matching = (addedTokensDecoder ?? [:]).filter { $0.value.content == marker }
      guard matching.count == 1, let entry = matching.first,
        let id = Int(entry.key), id >= 0, entry.value.special == .bool(true),
        entry.value.id == nil || entry.value.id == id
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Declare one special Inkling tokenizer ID for \(marker).")
      }
      return id
    }
  }

  static func resolved(
    _ data: Data, in directory: URL, tokenizerDirectory: URL? = nil, processor: Data? = nil
  ) throws -> Data {
    var config = try JSONDecoder.json5().decode([String: JSONValue].self, from: data)
    let missingMarkers = config["image_token_id"] == nil || config["audio_token_id"] == nil
    if missingMarkers {
      try resolveMediaTokens(
        &config,
        modelDirectory: directory,
        tokenizerDirectory: tokenizerDirectory ?? directory,
        processor: processor)
    }
    let file = directory.appending(component: "hf_quant_config.json")
    guard FileManager.default.fileExists(atPath: file.path) else {
      return missingMarkers ? try JSONEncoder().encode(config) : data
    }
    let decoder = JSONDecoder.json5()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let metadata = try decoder.decode(ExportMetadata.self, from: Data(contentsOf: file))
    guard metadata.quantization.quantAlgo == "NVFP4",
      metadata.quantization.groupSize == nvfp4GroupSize,
      metadata.quantization.kvCacheQuantAlgo == nil
        || metadata.quantization.kvCacheQuantAlgo == "none",
      case .object(var language) = config["text_config"],
      case .object(var visual) = config["vision_config"],
      case .int(let channels) = visual["n_channels"]
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the first-generation Inkling NVFP4 checkpoint sidecar and dimensions.")
    }

    let geometry = try decoder.decode(
      ExportText.self, from: JSONEncoder().encode(language))
    try schedules(geometry, channels: channels, language: &language, visual: &visual)
    config["text_config"] = .object(language)
    config["vision_config"] = .object(visual)
    if let declared = config["quantization_config"], declared != .null {
      let values = try JSONDecoder.json5().decode(
        ModelOptMetadata.self, from: JSONEncoder().encode(declared))
      guard values.method?.lowercased() == "modelopt",
        values.algorithm?.uppercased() == "NVFP4"
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Inkling quantization declarations disagree.")
      }
    }
    config["quantization_config"] = .object([
      "quant_method": .string("modelopt"), "quant_algo": .string("NVFP4"),
    ])
    return try JSONEncoder().encode(config)
  }

  private static func schedules(
    _ geometry: ExportText,
    channels: Int,
    language: inout [String: JSONValue],
    visual: inout [String: JSONValue]
  ) throws {
    let maximumLayers = 1_024
    let layers = geometry.numHiddenLayers
    let local = Set(geometry.localLayerIds)
    guard (1...maximumLayers).contains(layers), (0...layers).contains(geometry.denseMlpIdx),
      local.count == geometry.localLayerIds.count, local.allSatisfy((0..<layers).contains),
      geometry.modelMaxLength > 0, channels == rgbChannels
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the first-generation Inkling layer schedule and context.")
    }
    let attention = JSONValue.array(
      (0..<layers).map { index in
        .string(local.contains(index) ? "hybrid_sliding" : "full_attention")
      })
    let feedForward = JSONValue.array(
      (0..<layers).map { index in
        .string(index < geometry.denseMlpIdx ? "dense" : "moe")
      })
    if let existing = language["layer_types"], existing != attention {
      throw ModelFactoryError.invalidConfiguration("Inkling attention schedules disagree.")
    }
    if let existing = language["mlp_layer_types"], existing != feedForward {
      throw ModelFactoryError.invalidConfiguration("Inkling feed-forward schedules disagree.")
    }
    if let existing = language["max_position_embeddings"], existing != .int(geometry.modelMaxLength)
    {
      throw ModelFactoryError.invalidConfiguration("Inkling context limits disagree.")
    }
    if let existing = visual["num_channels"], existing != .int(channels) {
      throw ModelFactoryError.invalidConfiguration("Inkling vision channel counts disagree.")
    }
    language["layer_types"] = attention
    language["mlp_layer_types"] = feedForward
    language["max_position_embeddings"] = .int(geometry.modelMaxLength)
    visual["num_channels"] = .int(channels)
  }

  private static func resolveMediaTokens(
    _ config: inout [String: JSONValue],
    modelDirectory: URL,
    tokenizerDirectory: URL,
    processor data: Data?
  ) throws {
    let processorFile = modelDirectory.appending(component: "processor_config.json")
    let processor = try JSONDecoder.json5().decode(
      InklingProcessorMetadata.self, from: data ?? Data(contentsOf: processorFile))
    let tokenizerFile = tokenizerDirectory.appending(component: "tokenizer_config.json")
    let decoder = JSONDecoder.json5()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let entries = try decoder.decode(
      MediaTokenDeclarations.self, from: Data(contentsOf: tokenizerFile))
    for (key, marker) in [
      ("image_token_id", processor.imageMarker), ("audio_token_id", processor.audioMarker),
    ] {
      let id = try entries.id(for: marker)
      if let explicit = config[key], explicit != .int(id) {
        throw ModelFactoryError.invalidConfiguration(
          "Inkling model and tokenizer IDs disagree for \(marker).")
      }
      config[key] = .int(id)
    }
  }

  enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case architectures
    case text = "text_config"
    case vision = "vision_config"
    case audio = "audio_config"
    case imageToken = "image_token_id"
    case audioToken = "audio_token_id"
    case quantization
    case quantizationConfig = "quantization_config"
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    if values.contains(.quantization), try !values.decodeNil(forKey: .quantization) {
      throw ModelFactoryError.invalidConfiguration(
        "Use floating-point or raw ModelOpt NVFP4 Inkling weights.")
    }
    if let metadata = try values.decodeIfPresent(
      ModelOptMetadata.self, forKey: .quantizationConfig)
    {
      guard metadata.method?.lowercased() == "modelopt",
        metadata.algorithm?.uppercased() == "NVFP4"
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Use floating-point or raw ModelOpt NVFP4 Inkling weights.")
      }
      modelOpt = true
    } else {
      modelOpt = false
    }
    let family = try values.decode(String.self, forKey: .modelType)
    let architectures = try values.decode([String].self, forKey: .architectures)
    guard Self.modelTypes.contains(family), architectures == ["InklingForConditionalGeneration"]
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Select a first-generation Inkling checkpoint.")
    }
    text = try values.decode(InklingTextConfiguration.self, forKey: .text)
    vision = try values.decode(InklingVisionConfiguration.self, forKey: .vision)
    audio = try values.decode(InklingAudioConfiguration.self, forKey: .audio)
    imageToken = try values.decode(Int.self, forKey: .imageToken)
    audioToken = try values.decode(Int.self, forKey: .audioToken)
    guard imageToken != audioToken,
      [imageToken, audioToken].allSatisfy((0..<text.vocabulary).contains)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the distinct Inkling image and audio token IDs.")
    }
  }
}

// MARK: - InklingProcessorMetadata

struct InklingProcessorMetadata: Decodable {
  let processorClass: String
  let images: InklingImagePreprocessing
  let waveform: InklingWaveformConfiguration
  let imageMarker: String
  let audioMarker: String
  let minimum: Double?
  let maximum: Double?
  let buckets: Int?

  enum CodingKeys: String, CodingKey {
    case processorClass = "processor_class"
    case images = "image_processor"
    case waveform = "feature_extractor"
    case imageMarker = "image_token"
    case audioMarker = "audio_token"
    case minimum = "dmel_min_value"
    case maximum = "dmel_max_value"
    case buckets = "num_dmel_bins"
  }
}

// MARK: - InklingFactoryInput

struct InklingFactoryInput: Decodable {
  let model: InklingCheckpointConfiguration
  let processor: InklingProcessorMetadata
}

// MARK: - InklingModelAdmission

public enum InklingModelAdmission {
  public static func registerModelTypes() async {
    await registration.value
  }

  private static let registration = Task {
    let loaders = VLMProcessorLoadingRegistry.shared
    let processors = VLMProcessorTypeRegistry.shared
    for name in modelTypes {
      loaders.registerModelConfiguration(name) { data, model, tokenizer in
        try InklingCheckpointConfiguration.resolved(data, in: model, tokenizerDirectory: tokenizer)
      }
      await VLMTypeRegistry.shared.registerModelType(
        name,
        matches: { data in
          do {
            _ = try configuration(data)
            return true
          } catch {
            return false
          }
        },
        creator: { try InklingMultimodalModel(configuration($0)) })
    }
    await processors.registerProcessorType("InklingProcessor") { data, tokenizer in
      let input = try JSONDecoder.json5().decode(InklingFactoryInput.self, from: data)
      return try InklingReviewProcessor(input, tokenizer: tokenizer)
    }
  }

  public static let modelTypes = InklingCheckpointConfiguration.modelTypes

  public struct MediaProfile: Sendable {
    public let markers: [String: Int]
    public let maximumContext: Int
    public let configuration: Data
    public let packedExperts: PackedExperts?
  }

  public struct PackedExperts: Sendable {
    public let firstPackedLayer: Int
    public let layerCount: Int
    public let expertsPerLayer: Int
    public let expertsPerToken: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
  }

  static func configuration(_ data: Data) throws -> InklingCheckpointConfiguration {
    let model = try JSONDecoder.json5().decode(InklingCheckpointConfiguration.self, from: data)
    try model.text.validate()
    if model.modelOpt {
      _ = try packedExperts(model.text)
    } else if model.text.firstSparseLayer != nil {
      throw ModelFactoryError.invalidConfiguration(
        "Select a floating-point dense first-generation Inkling checkpoint.")
    }
    _ = try InklingVisionLayout.stages(model.vision, textWidth: model.text.hiddenSize)
    return model
  }

  private static func packedExperts(_ text: InklingTextConfiguration) throws -> PackedExperts {
    guard let first = text.firstSparseLayer, first > 0, first < text.layers - 1,
      text.mlpLayerTypes[first...].allSatisfy({ $0 != "dense" }),
      let geometry = try text.sparseGeometry(),
      geometry.hidden.isMultiple(of: nvfp4GroupSize),
      geometry.intermediate.isMultiple(of: nvfp4GroupSize)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use dense layers, one floating expert layer, and packed ModelOpt NVFP4 expert layers."
      )
    }
    return PackedExperts(
      firstPackedLayer: first + 1,
      layerCount: text.layers - first - 1,
      expertsPerLayer: geometry.routed,
      expertsPerToken: geometry.topK,
      hiddenSize: geometry.hidden,
      intermediateSize: geometry.intermediate)
  }

  public static func mediaProfile(
    configuration data: Data,
    processor: Data,
    directory: URL? = nil,
    tokenizerDirectory: URL? = nil
  ) throws -> MediaProfile {
    let source =
      try directory.map { path in
        try InklingCheckpointConfiguration.resolved(
          data, in: path, tokenizerDirectory: tokenizerDirectory, processor: processor)
      } ?? data
    let model = try configuration(source)
    let settings = try JSONDecoder.json5().decode(
      InklingProcessorMetadata.self, from: processor)
    guard settings.processorClass == "InklingProcessor",
      settings.buckets == nil || settings.buckets == model.audio.bucketCount,
      settings.waveform.melBins == model.audio.melBins,
      !settings.imageMarker.isEmpty, !settings.audioMarker.isEmpty,
      settings.imageMarker != settings.audioMarker
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Inkling processor and its media token markers.")
    }
    return MediaProfile(
      markers: [
        settings.imageMarker: model.imageToken, settings.audioMarker: model.audioToken,
      ],
      maximumContext: model.text.maxPositions,
      configuration: source,
      packedExperts: model.modelOpt ? try packedExperts(model.text) : nil)
  }
}

// MARK: - InklingReviewMessages

private struct InklingReviewMessages: MessageGenerator {
  func generate(message: Chat.Message) -> Message {
    var output = Qwen2VLMessageGenerator().generate(message: message)
    let clips = message.audios.map { _ in ["type": "audio"] }
    if let content = output["content"] as? [[String: String]] {
      output["content"] = clips + content
    }
    return output
  }
}

// MARK: - InklingReviewProcessor

struct InklingReviewProcessor: UserInputProcessor {
  let tokenizer: any Tokenizer
  let images: InklingImagePromptProcessor
  let audio: InklingAudioPromptProcessor

  init(_ input: InklingFactoryInput, tokenizer: any Tokenizer) throws {
    let model = input.model
    let settings = input.processor
    guard settings.processorClass == "InklingProcessor",
      settings.buckets == nil || settings.buckets == model.audio.bucketCount,
      model.imageToken != tokenizer.eosTokenId, model.audioToken != tokenizer.eosTokenId,
      tokenizer.convertTokenToId(settings.imageMarker) == model.imageToken,
      tokenizer.convertTokenToId(settings.audioMarker) == model.audioToken,
      tokenizer.encode(text: settings.imageMarker, addSpecialTokens: false) == [
        model.imageToken
      ],
      tokenizer.encode(text: settings.audioMarker, addSpecialTokens: false) == [
        model.audioToken
      ]
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Inkling processor and its media token markers.")
    }
    self.tokenizer = tokenizer
    images = try InklingImagePromptProcessor(
      settings.images,
      vision: model.vision,
      imageToken: model.imageToken,
      maximumPositions: model.text.maxPositions)
    audio = InklingAudioPromptProcessor(
      waveform: try InklingWaveformProcessor(
        settings.waveform,
        tower: model.audio,
        minimum: settings.minimum ?? defaultMinimum,
        maximum: settings.maximum ?? defaultMaximum),
      audioToken: model.audioToken,
      maximumPositions: model.text.maxPositions)
  }

  func prepare(input: UserInput) async throws -> LMInput {
    guard input.videos.isEmpty else {
      throw VLMError.processing(
        "Use still images and audio clips with this Inkling processor.")
    }
    let tokens: [Int]
    switch input.prompt {
    case .text(let prompt):
      tokens = tokenizer.encode(text: prompt, addSpecialTokens: false)
    case .messages(let messages):
      tokens = try tokenizer.applyChatTemplate(
        messages: messages, tools: input.tools, additionalContext: input.additionalContext)
    case .chat:
      tokens = try tokenizer.applyChatTemplate(
        messages: InklingReviewMessages().generate(from: input),
        tools: input.tools,
        additionalContext: input.additionalContext)
    }
    let image = try images.prepare(tokens: tokens, images: input.images)
    let sound = try await audio.prepare(
      tokens: image.tokens.asArray(Int.self), audio: input.audios)
    return LMInput(
      text: .init(tokens: sound.tokens),
      image: image.patches.map { .init(pixels: $0) },
      audio: sound.buckets.map { .init(features: $0) })
  }
}
