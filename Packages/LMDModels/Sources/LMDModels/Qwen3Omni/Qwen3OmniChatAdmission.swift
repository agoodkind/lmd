//
//  Qwen3OmniChatAdmission.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import MLXVLM

struct Qwen3OmniChatConfiguration: Decodable {
  let model: Qwen3OmniThinkerConfiguration
  let processor: AudioSettings

  struct AudioSettings: Decodable {
    let processorClass: String
    let featureSize: Int
    let samplingRate: Int
    let chunkLength: Int
    let fftSize: Int
    let hopLength: Int
    let imageProcessor: Qwen3VLProcessorConfiguration?

    enum CodingKeys: String, CodingKey {
      case processorClass = "processor_class"
      case featureSize = "feature_size"
      case samplingRate = "sampling_rate"
      case chunkLength = "chunk_length"
      case fftSize = "n_fft"
      case hopLength = "hop_length"
      case imageProcessor = "image_processor"
    }
  }

  func validate() throws {
    let maximumSeconds = 30
    let channels = 3
    guard processor.processorClass == Qwen3OmniChatAdmission.processorClass,
      processor.featureSize == model.audio.numMelBins,
      processor.samplingRate == Qwen3OmniWaveformProcessor.sampleRate,
      processor.fftSize == Qwen3OmniWaveformProcessor.fftSize,
      processor.hopLength == Qwen3OmniWaveformProcessor.hopLength,
      (1...maximumSeconds).contains(processor.chunkLength)
    else {
      throw ModelFactoryError.invalidConfiguration("Use the Qwen3 Omni Whisper audio processor.")
    }
    try model.validateVision()
    let vision = model.language.visionConfiguration
    guard let image = processor.imageProcessor,
      ["Qwen3VLImageProcessor", "Qwen2VLImageProcessor"].contains(image.imageProcessorType),
      image.temporalPatchSize == vision.temporalPatchSize, image.patchSize == vision.patchSize,
      image.mergeSize == vision.spatialMergeSize, image.minPixels > 0,
      image.maxPixels >= image.minPixels,
      image.imageMean.count == channels, image.imageMean.allSatisfy(\.isFinite),
      image.imageStd.count == channels, image.imageStd.allSatisfy({ $0 > 0 && $0.isFinite })
    else {
      throw ModelFactoryError.invalidConfiguration("Use the Qwen3 Omni still-image processor.")
    }
  }
}

// MARK: - Qwen3OmniChatAdmission

/// SwiftLM checks the checkpoint before it selects the Qwen3 Omni decoder.
public struct Qwen3OmniChatAdmission: Sendable {
  public static let modelType = "qwen3_omni_moe"
  public static let processorClass = "Qwen3OmniMoeProcessor"
  public let maximumContext: Int
  public let supportsVideo: Bool

  public static func registerModelTypes() async {
    await registration.value
  }

  private static let registration = Task {
    VLMProcessorLoadingRegistry.shared.registerModelConfiguration(modelType) { data, config in
      guard config.excludedComponents.isEmpty, config.weightFileSelection == .automatic,
        config.tokenizerDirectory.standardizedFileURL == config.modelDirectory.standardizedFileURL
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Load the complete Qwen3 Omni Thinker checkpoint with its local tokenizer."
        )
      }
      _ = try inspect(config.modelDirectory, configuration: data)
      return data
    }
    await VLMTypeRegistry.shared.registerModelType(modelType, matches: matches, creator: makeModel)
    await VLMProcessorTypeRegistry.shared.registerProcessorType(
      processorClass,
      creator: makeProcessor
    )
  }

  private static func hasVideo(_ model: Qwen3OmniThinkerConfiguration) -> Bool {
    guard let rate = model.videoPositionsPerSecond else { return false }
    return rate.isFinite && rate > 0
  }

  static func matches(_ configuration: Data) -> Bool {
    do {
      let model = try JSONDecoder.json5().decode(
        Qwen3OmniThinkerConfiguration.self,
        from: configuration
      )
      try model.validateVision()
      return true
    } catch {
      return false
    }
  }

  static func makeModel(_ configuration: Data) throws -> any LanguageModel {
    let model = try JSONDecoder.json5().decode(
      Qwen3OmniThinkerConfiguration.self,
      from: configuration
    )
    return try Qwen3OmniThinker(model, frameVideo: hasVideo(model))
  }

  static func makeProcessor(_ data: Data, _ tokenizer: any Tokenizer) throws
    -> any UserInputProcessor
  {
    let configuration = try JSONDecoder.json5().decode(Qwen3OmniChatConfiguration.self, from: data)
    return try Qwen3OmniChatProcessor(
      configuration,
      tokenizer: tokenizer,
      frameVideo: hasVideo(configuration.model)
    )
  }

  public static func inspect(_ directory: URL, configuration: Data) throws -> Self {
    let model = try JSONDecoder.json5().decode(
      Qwen3OmniThinkerConfiguration.self,
      from: configuration
    )
    let processor = try JSONDecoder.json5().decode(
      Qwen3OmniChatConfiguration.AudioSettings.self,
      from: Data(contentsOf: directory.appendingPathComponent("preprocessor_config.json"))
    )
    try Qwen3OmniChatConfiguration(model: model, processor: processor).validate()
    let language = model.language
    var markers = [
      model.audioTokenID, language.imageTokenId, language.visionStartTokenId,
      language.visionEndTokenId,
    ]
    if hasVideo(model) { markers.append(language.videoTokenId) }
    try validateMarkers(markers, directory: directory)
    try validateLocalWeights(directory, tied: language.textConfiguration.tieWordEmbeddings)
    return Self(
      maximumContext: language.textConfiguration.maxPositionEmbeddings,
      supportsVideo: hasVideo(model)
    )
  }

  private static func validateMarkers(_ expected: [Int], directory: URL) throws {
    struct TokenizerMetadata: Decodable {
      struct Token: Decodable {
        let id: Int
        let content: String
        let special: Bool
      }

      let addedTokens: [Token]
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let file = directory.appendingPathComponent("tokenizer.json")
    let metadata = try decoder.decode(TokenizerMetadata.self, from: Data(contentsOf: file))
    let markers = metadata.addedTokens.filter { expected.contains($0.id) }
    guard markers.count == expected.count, Set(markers.map(\.id)) == Set(expected),
      Set(markers.map(\.content)).count == expected.count,
      markers.allSatisfy({ $0.special && !$0.content.isEmpty })
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the local Qwen3 Omni tokenizer media markers."
      )
    }
  }

  private static func validateLocalWeights(_ directory: URL, tied: Bool) throws {
    var required: Set<String> = [
      "language_model.model.embed_tokens.weight",
      "audio_tower.conv2d1.weight", "audio_tower.proj2.weight",
      "vision_tower.patch_embed.proj.weight", "vision_tower.pos_embed.weight",
    ]
    if !tied { required.insert("language_model.lm_head.weight") }
    var found = Set<String>()
    for file in try safetensorWeightURLs(in: directory) {
      try Task.checkCancellation()
      let resource = try file.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey])
      guard let fileSize = resource.fileSize else {
        throw CocoaError(.fileReadUnknown, userInfo: [NSFilePathErrorKey: file.path])
      }
      for span in try safetensorSpansInFileOrder(url: file) {
        var name = span.name
        if name.hasPrefix("thinker.") { name = String(name.dropFirst("thinker.".count)) }
        if name.hasPrefix("visual.") { name = "vision_tower." + name.dropFirst("visual.".count) }
        if name.hasPrefix("model.") || name.hasPrefix("lm_head.") {
          name = "language_model." + name
        }
        guard required.contains(name) else { continue }
        guard span.byteCount > 0, span.byteOffset <= Int64(fileSize),
          span.byteCount <= Int64(fileSize) - span.byteOffset, found.insert(name).inserted
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Check Qwen3 Omni tensor storage for \(name)."
          )
        }
      }
    }
    guard found == required else {
      throw ModelFactoryError.invalidConfiguration(
        "Provide local Qwen3 Omni text, waveform and vision weights."
      )
    }
  }
}

// MARK: - Qwen3OmniThinker

extension Qwen3OmniThinker: VLMProcessorMetadataProviding {
  static func processorConfiguration(in directory: URL, context: VLMProcessorLoadingContext)
    throws -> VLMProcessorConfiguration
  {
    let processor = try Data(
      contentsOf: directory.appendingPathComponent("preprocessor_config.json")
    )
    let bundle = [
      "model": try JSONSerialization.jsonObject(with: context.configurationData),
      "processor": try JSONSerialization.jsonObject(with: processor),
    ]
    return VLMProcessorConfiguration(
      data: try JSONSerialization.data(withJSONObject: bundle),
      processorType: Qwen3OmniChatAdmission.processorClass
    )
  }
}
