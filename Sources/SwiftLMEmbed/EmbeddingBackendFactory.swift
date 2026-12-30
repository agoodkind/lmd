//
//  EmbeddingBackendFactory.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMBackend
import SwiftLMCore

private let log = AppLogger.logger(category: "EmbeddingBackendFactory")

public enum EmbeddingBackendFamily: Equatable, Sendable {
  case nvidiaMistralBidirectional(NVEmbeddingMetadata)
}

public enum EmbeddingBackendSelectionError: Equatable, Sendable, UnsupportedEmbeddingBackendError {
  case notEmbeddingModel(modelID: String)
  case missingConfig(modelID: String, path: String)
  case invalidConfig(modelID: String, path: String)
  case unsupportedEmbeddingBackend(
    modelID: String,
    modelType: String?,
    architectures: [String]
  )
  case unsupportedNVPooling(modelID: String, poolingMode: NVEmbeddingPoolingMode)

  public var description: String {
    switch self {
    case .notEmbeddingModel(let modelID):
      return "model \(modelID) is not an embedding model"
    case .missingConfig(let modelID, let path):
      return "embedding model \(modelID) is missing config.json at \(path)"
    case .invalidConfig(let modelID, let path):
      return "embedding model \(modelID) has invalid config.json at \(path)"
    case .unsupportedEmbeddingBackend(let modelID, let modelType, let architectures):
      let typeText = modelType ?? "unknown"
      let architectureText = architectures.isEmpty ? "none" : architectures.joined(separator: ",")
      return
        "unsupported embedding backend for \(modelID): model_type=\(typeText) architectures=\(architectureText)"
    case .unsupportedNVPooling(let modelID, let poolingMode):
      return "unsupported NVIDIA embedding pooling for \(modelID): \(poolingMode.rawValue)"
    }
  }
}

public enum EmbeddingBackendFactory {
  public static func makeBackend(
    descriptor: ModelDescriptor,
    tuning: EmbeddingRuntimeTuning = .fallback
  ) throws -> EmbeddingBackendProtocol {
    let family = try EmbeddingBackendSelector.select(descriptor: descriptor)
    switch family {
    case .nvidiaMistralBidirectional(let metadata):
      log.info(
        "embedding.backend_selected model=\(descriptor.id, privacy: .public) backend=nvidia_mistral_bidirectional"
      )
      return NVEmbeddingBackend(descriptor: descriptor, metadata: metadata, tuning: tuning)
    }
  }
}

public enum EmbeddingBackendSelector {
  public static func select(descriptor: ModelDescriptor) throws -> EmbeddingBackendFamily {
    guard descriptor.kind == .embedding else {
      throw EmbeddingBackendSelectionError.notEmbeddingModel(modelID: descriptor.id)
    }

    let config = try EmbeddingConfigFile.load(modelID: descriptor.id, modelDir: descriptor.path)
    if config.isNVIDIAMistralBidirectional {
      let metadata = try NVEmbeddingMetadata.load(
        modelID: descriptor.id,
        modelDir: descriptor.path,
        config: config
      )
      guard metadata.poolingMode == .meanTokens else {
        throw EmbeddingBackendSelectionError.unsupportedNVPooling(
          modelID: descriptor.id,
          poolingMode: metadata.poolingMode
        )
      }
      return .nvidiaMistralBidirectional(metadata)
    }

    throw EmbeddingBackendSelectionError.unsupportedEmbeddingBackend(
      modelID: descriptor.id,
      modelType: config.modelType,
      architectures: config.architectures
    )
  }
}

// MARK: - EmbeddingConfigFile

extension EmbeddingConfigFile {
  static func load(modelID: String, modelDir: String) throws -> EmbeddingConfigFile {
    let path = "\(modelDir)/config.json"
    guard FileManager.default.fileExists(atPath: path) else {
      throw EmbeddingBackendSelectionError.missingConfig(modelID: modelID, path: path)
    }
    do {
      let data = try Data(contentsOf: URL(fileURLWithPath: path))
      return try JSONDecoder().decode(Self.self, from: data)
    } catch {
      throw EmbeddingBackendSelectionError.invalidConfig(modelID: modelID, path: path)
    }
  }
}
