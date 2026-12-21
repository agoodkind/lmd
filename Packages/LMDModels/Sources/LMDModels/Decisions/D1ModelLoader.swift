//
//  D1ModelLoader.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXDecisions
import MLXLMCommon
import MLXVLM

public enum D1ModelLoader {
  public static func supportsD1(configuration: Data) throws -> Bool {
    struct Probe: Decodable {
      let descriptor: DecisionDescriptor

      init(from decoder: Decoder) throws {
        descriptor = try DecisionDescriptor(from: decoder, allowUnrelated: true)
      }
    }
    let descriptor = try JSONDecoder.json5().decode(Probe.self, from: configuration).descriptor
    guard descriptor.isDecision else { return false }
    guard let architecture = descriptor.architecture, architecture != .lfm3Omni else {
      throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
    }
    return true
  }

  public static func loadContainer(
    from directory: URL, using tokenizerLoader: any TokenizerLoader
  ) async throws -> DecisionContainer {
    let resolved = ResolvedModelConfiguration(directory: directory)
    return try await load(resolved: resolved, modelID: resolved.name, using: tokenizerLoader)
  }

  @preconcurrency
  public static func loadContainer(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    configuration: ModelConfiguration,
    progressHandler: @Sendable @escaping (Progress) -> Void
  ) async throws -> DecisionContainer {
    let resolved = try await resolve(
      configuration: configuration,
      from: downloader,
      useLatest: false,
      progressHandler: progressHandler)
    return try await load(resolved: resolved, modelID: configuration.name, using: tokenizerLoader)
  }

  private static func load(
    resolved: ResolvedModelConfiguration,
    modelID: String,
    using tokenizerLoader: any TokenizerLoader
  ) async throws -> DecisionContainer {
    let descriptor = try loadDescriptor(resolved)
    switch descriptor.architecture {
    case .d1, .d1Omni:
      return try await DecisionModelFactory.shared.loadContainer(
        resolved: resolved,
        modelID: modelID,
        using: tokenizerLoader)
    case .lfm3Omni:
      guard let settings = descriptor.settings else {
        throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
      }
      let directory = resolved.modelDirectory
      let processor = try Data(contentsOf: directory.appending(component: "processor_config.json"))
      let calibration = try D1Calibration.load(directory: directory)
      let labels = try D1SetPrompt.specialTokens(in: directory) + ["<|audio|>"]
      return try await DecisionModelFactory.shared.loadDecisionModel(
        resolved: resolved,
        modelID: modelID,
        using: tokenizerLoader
      ) { data in
        try LFM3OmniDecision(
          configuration: data,
          processor: processor,
          settings: settings,
          calibration: calibration,
          specialTokens: labels)
      }
    case .lfm3:
      guard let settings = descriptor.settings else {
        throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
      }
      let directory = resolved.modelDirectory
      let calibration = try D1Calibration.load(directory: directory)
      let labels = try D1SetPrompt.specialTokens(in: directory)
      var configuration = resolved
      configuration.messageGenerator = nil
      let context = try await VLMModelFactory.shared._load(
        configuration: configuration, tokenizerLoader: tokenizerLoader)
      let model = try LFM3Decision(
        context: context,
        settings: settings,
        calibration: calibration,
        specialTokens: labels)
      return DecisionContainer.wrapping(
        modelID: modelID, model: model, tokenizer: context.tokenizer)
    case nil:
      throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
    }
  }

  private static func loadDescriptor(_ resolved: ResolvedModelConfiguration) throws
    -> DecisionDescriptor
  {
    let url = resolved.modelDirectory.appending(component: "config.json")
    do {
      return try JSONDecoder.json5().decode(
        DecisionDescriptor.self, from: Data(contentsOf: url))
    } catch let error as DecodingError {
      throw ModelFactoryError.configurationDecodingError(
        url.lastPathComponent, resolved.name, error)
    } catch {
      throw ModelFactoryError.configurationFileError(
        url.lastPathComponent, resolved.name, error)
    }
  }
}
