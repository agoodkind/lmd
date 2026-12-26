//
//  ExpertModelLoader.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDWeights
import MLXLMCommon

/// Loads a text model that reads its routed experts from the checkpoint on demand.
public enum ExpertModelLoader {
  public static func load(
    configuration: ResolvedModelConfiguration,
    using tokenizerLoader: any TokenizerLoader
  ) async throws -> ModelContext {
    guard configuration.weightFileSelection == .automatic else {
      throw ModelFactoryError.invalidConfiguration(
        "Use automatic weight selection for streamed experts.")
    }
    let directory = configuration.modelDirectory
    if directory.pathExtension.lowercased() == "gguf", !directory.hasDirectoryPath {
      let checkpoint = try GGUFCheckpoint(url: directory, streamExperts: true)
      let factory = try factory(for: checkpoint.configuration) { _ in
        try checkpoint.streamingModel()
      }
      return try await GGUFCheckpoint.$streamed.withValue(checkpoint) {
        try await factory._load(configuration: configuration, tokenizerLoader: tokenizerLoader)
      }
    }

    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let layout = try ExpertLayout(directory: directory, data: data)
    let streaming = Qwen4ExpertStreaming(layout: layout)
    if case .deepseek = layout.target {
      return try await Qwen4ExpertStreaming.$loadingDeepSeek.withValue(streaming) {
        try await LLMModelFactory.shared._load(
          configuration: configuration, tokenizerLoader: tokenizerLoader)
      }
    }
    let factory = try factory(for: data) { _ in
      try layout.makeModel(streaming: streaming)
    }
    return try await factory._load(configuration: configuration, tokenizerLoader: tokenizerLoader)
  }

  private static func factory(
    for data: Data, creator: @escaping (Data) throws -> any LanguageModel
  ) throws -> LLMModelFactory {
    let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
    return LLMModelFactory(
      typeRegistry: ModelTypeRegistry(creators: [base.modelType: creator]),
      modelRegistry: LLMModelFactory.shared.modelRegistry)
  }
}
