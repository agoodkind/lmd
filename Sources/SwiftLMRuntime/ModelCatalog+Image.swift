//
//  ModelCatalog+Image.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXDecisions
import MLXLMCommon
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "ImageCapabilities")

// MARK: - ModelCatalog

extension ModelCatalog {
  static func validateDeepSeekV41ImageMarker(
    _ model: DeepseekV41VisionAdmission, in directory: URL
  ) throws {
    guard
      try imageMarkersMatch(
        [DeepseekV41VisionAdmission.imageMarker: model.imageTokenID],
        directory: directory,
        files: .default,
        requireAll: true,
        vocabulary: model.textVocabulary)
    else {
      throw ChatMemoryEstimate.EstimationError.invalid(
        "Provide the matching DeepSeek V4.1 image tokenizer.")
    }
  }

  static func checkpointMediaCapabilities(
    family: String?, encodeModel: () throws -> Data, modelDir: String, fileManager: FileManager
  ) -> ModelCapabilities? {
    if family == Qwen3OmniChatAdmission.modelType {
      do {
        let directory = URL(fileURLWithPath: modelDir, isDirectory: true)
        let omni = try Qwen3OmniChatAdmission.inspect(directory, configuration: encodeModel())
        return ModelCapabilities(
          vision: true,
          video: omni.supportsVideo,
          audio: true,
          videoSamplingFPS: omni.supportsVideo ? qwenFamilySamplingFPS() : nil)
      } catch {
        log.debug("catalog.invalid_qwen3_omni path=\(modelDir, privacy: .public)")
        return ModelCapabilities(text: false)
      }
    }
    if family == "deepseek_v41" {
      do {
        let directory = URL(fileURLWithPath: modelDir, isDirectory: true)
        let data = try encodeModel()
        let vision = try DeepseekV41VisionAdmission(configuration: data)
        guard try vision.hasLocalVisionWeights(in: directory) else { return .textOnly }
        try validateDeepSeekV41ImageMarker(vision, in: directory)
        return ModelCapabilities(vision: true)
      } catch {
        log.debug("catalog.invalid_v41_vision path=\(modelDir, privacy: .public)")
        return .textOnly
      }
    }
    if family == "lfm3_omni" {
      do {
        let directory = URL(fileURLWithPath: modelDir, isDirectory: true)
        let model = try inspectD1OmniAudio(
          configuration: encodeModel(), directory: directory, files: fileManager)
        guard model != nil else { return nil }
        return ModelCapabilities(audio: true)
      } catch {
        log.debug("catalog.invalid_d1_omni_metadata path=\(modelDir, privacy: .public)")
        return .textOnly
      }
    }
    guard let family, imageFamilies.contains(family) else { return nil }
    do {
      return try imageCapabilities(
        family: family, model: encodeModel(), modelDir: modelDir, fileManager: fileManager)
    } catch {
      log.debug("catalog.invalid_image_metadata path=\(modelDir, privacy: .public)")
      let supportsText =
        family != "unlimited_ocr"
        && !InklingModelAdmission.modelTypes.contains(family)
      return ModelCapabilities(text: supportsText)
    }
  }

  static func inspectD1OmniAudio(
    configuration: Data, directory: URL, files: FileManager = .default
  ) throws -> D1OmniAudioAdmission? {
    guard
      let model = try D1OmniAudioAdmission.inspect(
        configuration: configuration, directory: directory)
    else { return nil }
    guard try hasSafetensors(in: directory.path),
      try imageMarkersMatch(
        ["<|audio|>": model.audioTokenID],
        directory: directory,
        files: files,
        requireAll: true,
        boundaries: ["<|vision_start|>", "<|vision_end|>"],
        vocabulary: model.text.vocabularySize)
    else {
      throw ChatMemoryEstimate.EstimationError.invalid(
        "Provide local LFM3-Omni weights and matching audio span markers.")
    }
    return model
  }

  private struct D1OmniCatalogSettings: Decodable {
    let visionConfig: Vision?
    let audioConfig: JSONValue?

    struct Vision: Decodable {
      let modelType: String
      let hiddenSize: Int
      let numAttentionHeads: Int
      let numHiddenLayers: Int
      let intermediateSize: Int
    }

    var hasAudio: Bool {
      if case .object? = audioConfig { return true }
      return false
    }
  }

  private static func d1OmniCapabilities(model: Data) throws -> ModelCapabilities {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let config = try decoder.decode(D1OmniCatalogSettings.self, from: model)
    guard let vision = config.visionConfig, vision.modelType == "siglip2_vision_model",
      vision.hiddenSize > 0, vision.numAttentionHeads > 0,
      vision.hiddenSize.isMultiple(of: vision.numAttentionHeads),
      vision.numHiddenLayers > 0, vision.intermediateSize > 0
    else { return .textOnly }
    return ModelCapabilities(vision: true, audio: config.hasAudio)
  }

  static let imageFamilies: Set<String> = VisionMetadata.families.union(
    InklingModelAdmission.modelTypes.union([
      "d1_omni", "glm4v", "glm4v_moe", "glm5_next", "glm_ocr", "dots_ocr",
      "deepseekocr", "deepseekocr_2", "deepseek_vl_v2", "minimax_m3_vl", "unlimited_ocr",
      "kimi_k3", "kimi_k31",
    ]))

  static func imageCapabilities(
    family: String, model: Data, modelDir: String, fileManager: FileManager
  ) throws -> ModelCapabilities {
    if family == "d1_omni" { return try d1OmniCapabilities(model: model) }
    // MLXVLM prefers the preprocessor file even when both files declare a processor.
    let directory = URL(fileURLWithPath: modelDir)
    if InklingModelAdmission.modelTypes.contains(family) {
      return try inklingCapabilities(model: model, directory: directory, files: fileManager)
    }
    let preprocessor = directory.appendingPathComponent("preprocessor_config.json")
    switch family {
    case "kimi_k3", "kimi_k31": return .textOnly
    case "unlimited_ocr":
      let geometry = try UnlimitedOCRBase.inspect(directory: directory)
      let vision = try imageMarkersMatch(
        ["<image>": geometry.imageTokenID],
        directory: directory,
        files: fileManager,
        requireAll: true)
      return ModelCapabilities(text: false, vision: vision)
    case "glm5_next":
      return try glmCapabilities(model: model, directory: directory, files: fileManager)
    case "minimax_m3_vl":
      return try miniMaxCapabilities(model: model, directory: directory, files: fileManager)
    case "glm4v_moe":
      return try glm45VCapabilities(model: model, processor: preprocessor, files: fileManager)
    default: break
    }
    let processor = directory.appendingPathComponent("processor_config.json")
    let selected = fileManager.fileExists(atPath: preprocessor.path) ? preprocessor : processor
    if VisionMetadata.families.contains(family) {
      let flashNext = family == "qwen4_exp"
      if flashNext, selected != preprocessor { return .textOnly }
      let data =
        fileManager.fileExists(atPath: selected.path) ? try Data(contentsOf: selected) : nil
      guard
        let vision = try VisionMetadata.resolve(
          family: family, model: model, directory: directory, processor: data),
        try imageMarkersMatch(
          vision.markers,
          directory: directory,
          files: fileManager,
          requireAll: flashNext || family == "qwen3_8")
      else { return .textOnly }
      return vision.capabilities
    }
    return try legacyImageCapabilities(
      family: family, model: model, processor: selected, files: fileManager)
  }

  private static func inklingCapabilities(
    model: Data, directory: URL, files: FileManager
  ) throws -> ModelCapabilities {
    let processor = try Data(contentsOf: directory.appendingPathComponent("processor_config.json"))
    let profile = try InklingModelAdmission.mediaProfile(
      configuration: model,
      processor: processor,
      directory: directory)
    guard
      try imageMarkersMatch(profile.markers, directory: directory, files: files, requireAll: true)
    else { return ModelCapabilities(text: false) }
    return ModelCapabilities(vision: true, audio: true)
  }

  private static func legacyImageCapabilities(
    family: String, model: Data, processor: URL, files: FileManager
  ) throws -> ModelCapabilities {
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    let directory = processor.deletingLastPathComponent()
    let data = try Data(contentsOf: processor)
    log.debug("catalog.checking_image family=\(family, privacy: .public)")
    switch family {
    case "glm4v":
      let config = try decoder.decode(Glm4VConfiguration.self, from: model)
      try config.validate(processor: decoder.decode(GlmOcrProcessorConfiguration.self, from: data))
      let markers = [
        "<|image|>": config.imageTokenId, "<|begin_of_image|>": config.imageStartTokenId,
        "<|end_of_image|>": config.imageEndTokenId,
      ]
      guard try imageMarkersMatch(markers, directory: directory, files: files) else {
        return .textOnly
      }
    case "deepseekocr", "deepseekocr_2", "deepseek_vl_v2":
      guard
        try deepseekOCRMarkersMatch(
          model: model, processor: data, directory: directory, files: files)
      else {
        return .textOnly
      }
    case "dots_ocr":
      let config = try decoder.decode(DotsOcrConfiguration.self, from: model)
      try config.validate(processor: decoder.decode(DotsOcrProcessorConfiguration.self, from: data))
    default:
      _ = try decoder.decode(GlmOcrConfiguration.self, from: model)
      let base = try decoder.decode(BaseProcessorConfiguration.self, from: data)
      guard base.processorClass == "Glm46VProcessor" else { return .textOnly }
      _ = try decoder.decode(GlmOcrProcessorConfiguration.self, from: data)
    }
    return ModelCapabilities(text: true, vision: true, video: false)
  }

  private static func glm45VCapabilities(model: Data, processor: URL, files: FileManager) throws
    -> ModelCapabilities
  {
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    let config = try decoder.decode(Glm4VMoEConfiguration.self, from: model)
    let processorData = try Data(contentsOf: processor)
    try config.validate(
      processor: decoder.decode(GlmOcrProcessorConfiguration.self, from: processorData))
    let matched = try imageMarkersMatch(
      config.imageMarkers,
      directory: processor.deletingLastPathComponent(),
      files: files,
      requireAll: true,
      ordinary: ["<|image|>"])
    return ModelCapabilities(vision: matched)
  }

  private static func deepseekOCRMarkersMatch(
    model: Data, processor: Data, directory: URL, files: FileManager
  ) throws -> Bool {
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    let settings = try decoder.decode(DeepseekOCRProcessorConfiguration.self, from: processor)
    if try ChatMemoryEstimate.isDeepseekOCR2(model) {
      let config = try decoder.decode(DeepseekOCR2VisionConfiguration.self, from: model)
      try config.validate(processor: settings)
      return try imageMarkersMatch(
        ["<image>": config.imageTokenID], directory: directory, files: files, requireAll: true)
    }
    let config = try decoder.decode(DeepseekOCRConfiguration.self, from: model)
    try config.validate(processor: settings)
    return try imageMarkersMatch(
      ["<image>": config.imageTokenId], directory: directory, files: files)
  }

  private static func glmCapabilities(
    model: Data, directory: URL, files: FileManager
  ) throws -> ModelCapabilities {
    let media = try ChatMemoryEstimate.GLMVision(metadata: model, directory: directory)
    guard
      try imageMarkersMatch(
        media.config.markers,
        directory: directory,
        files: files,
        requireAll: true,
        ordinary: ["<|image|>", "<|video|>"])
    else { return .textOnly }
    let fps = media.videoSettings?.fps
    return ModelCapabilities(vision: true, video: fps != nil, videoSamplingFPS: fps)
  }

  private static func miniMaxCapabilities(
    model: Data, directory: URL, files: FileManager
  ) throws -> ModelCapabilities {
    let media = try ChatMemoryEstimate.MiniMaxVision(metadata: model, directory: directory)
    guard
      try imageMarkersMatch(
        media.markers,
        directory: directory,
        files: files,
        requireAll: true,
        boundaries: ["]<]start of image[>[", "]<]end of image[>["],
        vocabulary: media.config.text.vocabularySize)
    else { return .textOnly }
    return ModelCapabilities(
      text: true, vision: true, video: true, videoSamplingFPS: media.frameRate)
  }

  private static func imageMarkersMatch(
    _ markers: [String: Int],
    directory: URL,
    files: FileManager,
    requireAll: Bool = false,
    boundaries: Set<String> = [],
    vocabulary: Int = .max,
    ordinary: Set<String> = []
  ) throws -> Bool {
    struct Metadata: Decodable {
      struct Token: Decodable {
        let content: String
        let id: Int?
        let special: JSONValue?
      }

      let addedTokens: [Token]?
      let addedTokensDecoder: [String: Token]?
    }

    var found: Set<String> = []
    var resolved = markers
    var owners = [Int: String]()
    func matches(_ token: Metadata.Token, _ id: Int?) -> Bool {
      if !boundaries.isEmpty, let id {
        guard token.id == nil || token.id == id, owners[id] == nil || owners[id] == token.content
        else { return false }
        owners[id] = token.content
      }
      if boundaries.contains(token.content) {
        guard let id, (0..<vocabulary).contains(id),
          token.special == nil || token.special == .bool(true),
          resolved[token.content] == nil || resolved[token.content] == id
        else { return false }
        resolved[token.content] = id
        found.insert(token.content)
        return true
      }
      if let expected = markers[token.content] {
        guard id == expected else { return false }
        if requireAll {
          let regular = ordinary.contains(token.content) && token.special == .bool(false)
          let special = token.special == nil || token.special == .bool(true)
          guard special || regular else { return false }
          if !ordinary.isEmpty, let explicit = token.id, explicit != id { return false }
          found.insert(token.content)
        }
        return true
      }
      guard let id else { return true }
      return !markers.values.contains(id)
    }

    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    for name in ["tokenizer_config.json", "tokenizer.json"] {
      let url = directory.appendingPathComponent(name)
      guard files.fileExists(atPath: url.path) else { continue }
      let metadata = try decoder.decode(Metadata.self, from: Data(contentsOf: url))
      for (key, token) in metadata.addedTokensDecoder ?? [:] where !matches(token, Int(key)) {
        return false
      }
      for token in metadata.addedTokens ?? [] where !matches(token, token.id) {
        return false
      }
    }
    return !requireAll
      || (found.count == markers.count + boundaries.count
        && Set(resolved.values).count == found.count)
  }
}
