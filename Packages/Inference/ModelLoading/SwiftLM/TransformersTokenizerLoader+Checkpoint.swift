//
//  TransformersTokenizerLoader+Checkpoint.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import Hub
import LMDModels
import MLXLMCommon
import Tokenizers

private let log = AppLogger.logger(category: "TransformersTokenizerLoaderCheckpoint")

extension TransformersTokenizerLoader {
  func compatibleTemplate(_ source: String) -> String {
    let template = QwenChatTemplate.compatible(source)
    guard flint else { return template }
    // Swift Jinja drops the backslash on hexadecimal escapes. Flint strips a literal NUL.
    return template.replacingOccurrences(of: #""\x00""#, with: "\"\u{0}\"")
  }

  func tokenizer(at effectiveDirectory: URL) async throws -> any MLXLMCommon.Tokenizer {
    let files = LanguageModelConfigurationFromHub(modelFolder: effectiveDirectory)
    guard var config = try await files.tokenizerConfig else {
      throw Tokenizers.TokenizerError.missingConfig
    }
    if flint, config.chatTemplate.string()?.isEmpty != false {
      throw ValidationError("Load the Flint checkpoint with its chat template.")
    }
    if let template = config.chatTemplate.string(), var fields = config.dictionary() {
      let compatible = compatibleTemplate(template)
      if compatible != template {
        fields["chat_template"] = .init(compatible)
        config = Config(fields)
      }
    }
    let tokenizerData = try await files.tokenizerData
    let model: Config = tokenizerData.model
    if model.type.string() == "WordLevel" {
      throw ValidationError("Use a supported tokenizer for \(modelId). WordLevel is unsupported.")
    }
    if model.type.string() == "BPE", model.merges.array() == nil {
      throw ValidationError("Add a merges array to tokenizer.json for \(modelId).")
    }
    let tokenizer = try PreTrainedTokenizer(tokenizerConfig: config, tokenizerData: tokenizerData)
    return TransformersTokenizerBridge(
      tokenizer, modelId: modelId, template: config.chatTemplate.string())
  }

  static func tokenizerDirectory(in directory: URL) -> URL {
    // Qwen4 publishes its Swift-compatible BPE tokenizer in a separate directory.
    let files = FileManager.default
    if files.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path) {
      return directory
    }
    let compatibility = directory.appendingPathComponent("tokenizer-compat", isDirectory: true)
    guard files.fileExists(atPath: compatibility.appendingPathComponent("tokenizer.json").path)
    else { return directory }
    return compatibility
  }
}
