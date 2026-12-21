//
//  LMDModelTypes+DeepseekOCR.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import MLXVLM

extension LMDModelTypes {
  static func registerDeepseekOCR() async {
    _ = ocrResolvers
    let models = VLMTypeRegistry.shared
    let processors = VLMProcessorTypeRegistry.shared
    for key in ["deepseekocr", "deepseekocr_2", "deepseek_vl_v2"] {
      await models.registerModelType(key) { data in
        let decoder = JSONDecoder.json5()
        if try key == "deepseekocr_2"
          || (key == "deepseek_vl_v2" && DeepseekOCR2.isDeclaration(data))
        {
          return try DeepseekOCR2(decoder.decode(DeepseekOCR2VisionConfiguration.self, from: data))
        }
        return try DeepseekOCR(decoder.decode(DeepseekOCRConfiguration.self, from: data))
      }
    }
    await processors.registerProcessorType("DeepseekOCRProcessor") { data, tokenizer in
      let settings = try JSONDecoder.json5().decode(
        DeepseekOCRProcessorConfiguration.self, from: data)
      return DeepseekOCRProcessor(settings, tokenizer: tokenizer)
    }
    await processors.registerProcessorType("DeepseekOCR2Processor") { data, tokenizer in
      let settings = try JSONDecoder.json5().decode(
        DeepseekOCRProcessorConfiguration.self, from: data)
      return DeepseekOCR2Processor(settings, tokenizer: tokenizer)
    }
  }

  private static let ocrResolvers: Void = {
    let registry = VLMProcessorLoadingRegistry.shared
    registry.register(DeepseekOCRResolver())
    registry.registerContextLoader(for: "unlimited_ocr") { configuration, loader in
      let directory = configuration.modelDirectory
      guard configuration.excludedComponents.isEmpty,
        configuration.weightFileSelection == .automatic,
        configuration.tokenizerDirectory.standardizedFileURL == directory.standardizedFileURL
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Load the complete Unlimited-OCR checkpoint with its local tokenizer.")
      }
      return try await UnlimitedOCRBase.load(from: directory, tokenizerLoader: loader)
    }
  }()
}

// MARK: - DeepseekOCRResolver

private struct DeepseekOCRResolver: VLMProcessorLoadingResolver {
  func processorType(
    for context: VLMProcessorLoadingContext,
    declaredProcessorType _: String?
  ) throws -> String? {
    if ["deepseekocr_2", "deepseek_vl_v2"].contains(context.modelType),
      try DeepseekOCR2.isDeclaration(context.configurationData)
    {
      return "DeepseekOCR2Processor"
    }
    guard ["deepseekocr", "deepseek_vl_v2"].contains(context.modelType) else { return nil }
    return "DeepseekOCRProcessor"
  }
}

// MARK: - DeepseekOCR

extension DeepseekOCR: VLMProcessorConfiguring {
  public func configuredProcessor(
    _ candidate: any UserInputProcessor,
    in _: URL,
    tokenizerDirectory _: URL
  ) throws -> any UserInputProcessor {
    guard let processor = candidate as? DeepseekOCRProcessor else {
      throw ModelFactoryError.invalidConfiguration("DeepSeek-OCR requires DeepseekOCRProcessor.")
    }
    try config.validate(processor: processor.config)
    return processor
  }
}

// MARK: - DeepseekOCR2

extension DeepseekOCR2: VLMProcessorConfiguring {
  func configuredProcessor(
    _ candidate: any UserInputProcessor,
    in _: URL,
    tokenizerDirectory _: URL
  ) throws -> any UserInputProcessor {
    guard var processor = candidate as? DeepseekOCR2Processor else {
      throw ModelFactoryError.invalidConfiguration("DeepSeek-OCR-2 requires its page processor.")
    }
    try processor.bind(configuration)
    return processor
  }
}
