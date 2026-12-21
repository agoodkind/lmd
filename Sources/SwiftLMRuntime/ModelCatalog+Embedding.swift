//
//  ModelCatalog+Embedding.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "ModelCatalog")

extension ModelCatalog {
  static func declaredModelKind(
    modelDir: String,
    modelType: String?,
    architectures: [String],
    codeEmbedding: Bool
  ) -> ModelKind? {
    if DeepseekOCR2VisionConfiguration.matches(modelType: modelType, architectures: architectures) {
      return .chat
    }
    switch modelType {
    case "unlimited_ocr": return .chat
    case "colqwen2_5": return .embedding
    case "d1_omni": return .chat
    case "siglip" where architectures.isEmpty || architectures == ["SiglipModel"]: return .embedding
    case "siglip2" where architectures == ["Siglip2Model"]: return .embedding
    case "qwen2": return codeEmbedding ? .embedding : .chat
    case "lfm2":
      return architectures.contains("Lfm2BidirectionalModel") ? .embedding : .chat
    case "qwen3_vl":
      return ModelKind.qwen3VLEmbedding(directory: modelDir, architectures: architectures)
        ? .embedding : .chat
    default: return nil
    }
  }

  static func embeddingCapabilities(modelDir: String, fileManager: FileManager) -> ModelCapabilities
  {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    do {
      guard let data = fileManager.contents(atPath: "\(modelDir)/config.json") else {
        return .textOnly
      }
      let model = try decoder.decode(EmbeddingMetadata.self, from: data)
      if ["siglip", "siglip2"].contains(model.modelType) {
        let directory = URL(fileURLWithPath: modelDir)
        return ModelCapabilities(
          text: Siglip2ImageEmbedding.supportsTextCheckpoint(at: directory),
          vision: Siglip2ImageEmbedding.supportsCheckpoint(at: directory))
      }
      guard let file = model.processorFile,
        let contents = fileManager.contents(atPath: "\(modelDir)/\(file)")
      else { return .textOnly }
      let processor = try decoder.decode(EmbeddingProcessor.self, from: contents)
      return model.capabilities(processor: processor)
    } catch {
      log.debug("catalog.invalid_embedding_metadata path=\(modelDir, privacy: .public)")
      return .textOnly
    }
  }
}

// MARK: - EmbeddingMetadata

private struct EmbeddingMetadata: Decodable {
  let modelType: String
  let vlmConfig: VLM?
  let visionConfig: EncoderSettings?
  let imageTokenId: Int?
  let boiTokenId: Int?
  let eoiTokenId: Int?
  let audioConfig: EncoderSettings?
  let audioTokenId: Int?
  let boaTokenId: Int?
  let eoaTokenId: Int?
  let eoaTokenIndex: Int?

  var processorFile: String? {
    switch modelType {
    case "embedding_gemma2": "processor_config.json"
    case "colqwen2_5", "qwen3_vl": "preprocessor_config.json"
    default: nil
    }
  }

  func capabilities(processor: EmbeddingProcessor) -> ModelCapabilities {
    if modelType == "colqwen2_5" {
      return ModelCapabilities(
        vision: vlmConfig?.visionConfig != nil && vlmConfig?.imageTokenId != nil)
    }
    let images = visionConfig != nil && imageTokenId != nil
    if modelType == "qwen3_vl" { return ModelCapabilities(vision: images) }
    let vision = images && boiTokenId != nil && eoiTokenId != nil
    let audio =
      audioConfig != nil && processor.featureExtractor != nil
      && audioTokenId != nil && boaTokenId != nil && (eoaTokenId != nil || eoaTokenIndex != nil)
    return ModelCapabilities(vision: vision, audio: audio)
  }

  struct VLM: Decodable {
    let visionConfig: EncoderSettings?
    let imageTokenId: Int?
  }
}

// MARK: - EmbeddingProcessor

private struct EmbeddingProcessor: Decodable {
  let featureExtractor: EncoderSettings?
}

// MARK: - EncoderSettings

private struct EncoderSettings: Decodable {
  let hiddenSize: Int?
}
