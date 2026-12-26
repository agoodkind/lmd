//
//  ModelFamilyProbe.swift
//  MLXInferenceCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "ModelFamilyProbe")

struct ModelFamilyProbe {
  let configuration: ModelConfiguration
  let downloader: (any Downloader)?
  let directory: URL
  let modelType: String?
  let languageOnly: Bool
  let hasVisionConfig: Bool
  let hasVisionField: Bool

  // These families resolve their own processor metadata before the generic probe reads it.
  func inspect(metadata: () throws -> Data) async throws -> ModelArchitectureInfo? {
    if let type = modelType, InklingModelAdmission.modelTypes.contains(type) {
      let data = try metadata()
      let processor = try Data(
        contentsOf: directory.appendingPathComponent("processor_config.json"))
      let tokenizer = try await tokenizerDirectory()
      let profile = try InklingModelAdmission.mediaProfile(
        configuration: data,
        processor: processor,
        directory: directory,
        tokenizerDirectory: tokenizer)
      guard try matchesTokenizer(profile.markers, in: tokenizer) else {
        throw ModelFactoryError.invalidConfiguration("Check the Inkling tokenizer media markers.")
      }
      return ModelArchitectureInfo(
        modelType: type,
        processorClass: "InklingProcessor",
        supportsVision: true,
        inklingContextLimit: profile.maximumContext)
    }
    if modelType == "deepseek_v41" {
      let compatible = try deepseekV41Vision(metadata)
      return ModelArchitectureInfo(
        modelType: "deepseek_v41",
        processorClass: compatible ? "DeepseekV41VisionProcessor" : nil,
        supportsVision: compatible)
    }
    if modelType == Qwen3OmniChatAdmission.modelType {
      guard case .directory = configuration.id else {
        throw ModelFactoryError.invalidConfiguration(
          "Provide a local Qwen3 Omni Thinker checkpoint.")
      }
      let tokenizer = try await tokenizerDirectory()
      guard tokenizer.standardizedFileURL == directory.standardizedFileURL else {
        throw ModelFactoryError.invalidConfiguration(
          "Use the Qwen3 Omni checkpoint's local tokenizer.")
      }
      let profile = try Qwen3OmniChatAdmission.inspect(
        directory, configuration: metadata())
      // The standalone inference engine can load a model before the server starts.
      await Qwen3OmniChatAdmission.registerModelTypes()
      return ModelArchitectureInfo(
        modelType: Qwen3OmniChatAdmission.modelType,
        processorClass: Qwen3OmniChatAdmission.processorClass,
        supportsVision: true,
        qwen3OmniContextLimit: profile.maximumContext)
    }
    if modelType == "minimax_m3_vl" {
      let compatible = try await miniMaxVision(metadata)
      return ModelArchitectureInfo(
        modelType: "minimax_m3_vl",
        processorClass: compatible ? "MiniMaxM3VLProcessor" : nil,
        supportsVision: compatible)
    }
    if modelType == "glm5_next" {
      let compatible = try await glm5Vision(metadata)
      return ModelArchitectureInfo(
        modelType: "glm5_next",
        processorClass: compatible ? "Glm5NextProcessor" : nil,
        supportsVision: compatible)
    }
    return nil
  }

  func inspectProcessor(
    _ processorClass: String?,
    architectures: [String]?,
    tokenID: (String) -> Int?,
    metadata: () throws -> Data,
    processor: () throws -> Data?
  ) async throws -> ModelArchitectureInfo? {
    if modelType == "unlimited_ocr" {
      let geometry = try UnlimitedOCRBase.inspect(directory: directory)
      let tokenizer = try await tokenizerDirectory()
      guard tokenizer.standardizedFileURL == directory.standardizedFileURL,
        try matchesTokenizer(["<image>": geometry.imageTokenID], in: tokenizer)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Provide the local Unlimited-OCR image tokenizer.")
      }
      return ModelArchitectureInfo(
        modelType: modelType,
        processorClass: "UnlimitedOcrProcessor",
        supportsVision: true,
        architectures: architectures)
    }
    if modelType == "glm4v_moe" {
      let compatible = try await glm4VMoEVision(metadata, processor: processor)
      return ModelArchitectureInfo(
        modelType: modelType, processorClass: processorClass, supportsVision: compatible)
    }
    if modelType == "qwen4_exp" {
      let data = try metadata()
      let compatible = try await flashNextVision(data, processor: processor, tokenID: tokenID)
      var info = ModelArchitectureInfo(
        modelType: modelType, processorClass: processorClass, supportsVision: compatible)
      info.flashNextContextLimit = try JSONDecoder().decode(
        FlashNextDraft.Context.self, from: data
      ).limit
      return info
    }
    return nil
  }

  private func glm4VMoEVision(_ metadata: () throws -> Data, processor: () throws -> Data?)
    async throws -> Bool
  {
    let model: Glm4VMoEConfiguration
    do {
      guard let data = try processor() else { return false }
      let decoder = JSONDecoder()
      model = try decoder.decode(
        Glm4VMoEConfiguration.self, from: metadata())
      try model.validate(
        processor: decoder.decode(
          GlmOcrProcessorConfiguration.self, from: data))
    } catch is DecodingError {
      return false
    } catch is ModelFactoryError {
      return false
    }
    let tokenizer = try await tokenizerDirectory()
    return try matchesTokenizer(model.imageMarkers, in: tokenizer, ordinary: ["<|image|>"])
  }

  private func glm5Vision(_ metadata: () throws -> Data) async throws -> Bool {
    let file = directory.appendingPathComponent("preprocessor_config.json")
    guard !languageOnly, hasVisionConfig,
      FileManager.default.fileExists(atPath: file.path)
    else { return false }
    let tokenizer = try await tokenizerDirectory()
    do {
      let model = try metadata()
      try GLM5NextVision.validate(configuration: model, processor: Data(contentsOf: file))
      let parsed = try JSONDecoder().decode(GLM5NextVisionConfiguration.self, from: model)
      return try matchesTokenizer(
        parsed.markers, in: tokenizer, ordinary: ["<|image|>", "<|video|>"])
    } catch is DecodingError {
      return false
    } catch is ModelFactoryError {
      return false
    } catch is VLMError {
      return false
    }
  }

  private func deepseekV41Vision(_ metadata: () throws -> Data) throws -> Bool {
    guard case .directory = configuration.id,
      !languageOnly, hasVisionField
    else { return false }
    let data = try metadata()
    let vision: DeepseekV41VisionAdmission
    do {
      vision = try DeepseekV41VisionAdmission(configuration: data)
    } catch {
      return false
    }
    guard try vision.hasLocalVisionWeights(in: directory) else { return false }
    return try matchesTokenizer(
      [DeepseekV41VisionAdmission.imageMarker: vision.imageTokenID],
      in: directory,
      vocabulary: vision.textVocabulary)
  }

  private func miniMaxVision(_ metadata: () throws -> Data) async throws -> Bool {
    guard !languageOnly, hasVisionConfig else {
      return false
    }
    let model = try metadata()
    let processorDirectory: URL
    if case let .id(name, revision) = configuration.id, let downloader {
      processorDirectory = try await downloader.download(
        id: name,
        revision: revision,
        matching: [
          "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
        ],
        useLatest: false
      ) { _ in
        // The probe does not report download progress.
      }
    } else {
      processorDirectory = directory
    }
    guard
      FileManager.default.fileExists(
        atPath: processorDirectory.appendingPathComponent("processor_config.json").path)
    else { return false }
    let tokenizer = try await tokenizerDirectory()
    do {
      let data = try MiniMaxM3VLProcessorConfiguration.resolve(directory: processorDirectory)
      try MiniMaxM3VL.validate(configuration: model, processor: data)
      let parsed = try JSONDecoder().decode(MiniMaxM3VLConfiguration.self, from: model)
      let markers = ["]<]image[>[": parsed.imageTokenIndex, "]<]video[>[": parsed.videoTokenIndex]
      return try matchesTokenizer(
        markers,
        in: tokenizer,
        boundaries: ["]<]start of image[>[", "]<]end of image[>["],
        vocabulary: parsed.text.vocabularySize)
    } catch is DecodingError {
      return false
    } catch is ModelFactoryError {
      return false
    } catch is VLMError {
      return false
    }
  }

  private func flashNextVision(
    _ metadata: Data, processor: () throws -> Data?, tokenID: (String) -> Int?
  ) async throws -> Bool {
    guard !languageOnly,
      let start = tokenID("vision_start_token_id"),
      let end = tokenID("vision_end_token_id"),
      let image = tokenID("image_token_id"),
      let video = tokenID("video_token_id")
    else { return false }
    do {
      guard let data = try processor() else { return false }
      try Qwen4MoE.validateFlashNext(configuration: metadata, processor: data)
    } catch {
      return false
    }

    let markers = [
      "<|vision_start|>": start, "<|vision_end|>": end,
      "<|image_pad|>": image, "<|video_pad|>": video,
    ]
    let tokenizer = try await tokenizerDirectory()
    return try matchesTokenizer(markers, in: tokenizer)
  }

  private func tokenizerDirectory() async throws -> URL {
    let source: TokenizerSource
    if let tokenizer = configuration.tokenizerSource {
      source = tokenizer
    } else {
      switch configuration.id {
      case .directory(let url): source = .directory(url)
      case let .id(id, revision): source = .id(id, revision: revision)
      }
    }
    switch source {
    case .directory(let url):
      return url
    case let .id(id, revision):
      guard let downloader else {
        throw ModelConfiguration.DirectoryError.unresolvedTokenizerDirectory(id)
      }
      return try await downloader.download(
        id: id,
        revision: revision,
        matching: ["tokenizer_config.json", "tokenizer.json"],
        useLatest: false
      ) { _ in
        // The probe does not report download progress.
      }
    }
  }
}
