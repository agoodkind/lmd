//
//  ModelCatalog+OCR.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "OCRCapabilities")

// MARK: - ModelCatalog

extension ModelCatalog {
  static let ocrFamilies = ["glm_ocr", "dots_ocr", "deepseekocr", "deepseek_vl_v2"]

  static func ocrCapabilities(
    family: String, model: Data, modelDir: String, fileManager: FileManager
  ) throws -> ModelCapabilities {
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    // MLXVLM prefers the preprocessor file even when both files declare a processor.
    let directory = URL(fileURLWithPath: modelDir)
    let preprocessor = directory.appendingPathComponent("preprocessor_config.json")
    let processor = directory.appendingPathComponent("processor_config.json")
    let selected = fileManager.fileExists(atPath: preprocessor.path) ? preprocessor : processor
    let data = try Data(contentsOf: selected)
    log.debug("catalog.checking_ocr family=\(family, privacy: .public)")
    switch family {
    case "deepseekocr", "deepseek_vl_v2":
      let config = try decoder.decode(DeepseekOCRConfiguration.self, from: model)
      try config.validate(
        processor: decoder.decode(DeepseekOCRProcessorConfiguration.self, from: data))
      guard try imageMarkerMatches(config.imageTokenId, directory: directory, files: fileManager)
      else { return .textOnly }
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

  private static func imageMarkerMatches(_ id: Int, directory: URL, files: FileManager) throws
    -> Bool
  {
    struct Metadata: Decodable {
      struct Token: Decodable {
        let content: String
        let id: Int?
      }

      let addedTokens: [Token]?
      let addedTokensDecoder: [String: Token]?
    }

    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    for name in ["tokenizer_config.json", "tokenizer.json"] {
      let url = directory.appendingPathComponent(name)
      guard files.fileExists(atPath: url.path) else { continue }
      let metadata = try decoder.decode(Metadata.self, from: Data(contentsOf: url))
      for (key, token) in metadata.addedTokensDecoder ?? [:]
      where (token.content == "<image>") != (Int(key) == id) {
        return false
      }
      for token in metadata.addedTokens ?? []
      where (token.content == "<image>") != (token.id == id) {
        return false
      }
    }
    return true
  }
}
