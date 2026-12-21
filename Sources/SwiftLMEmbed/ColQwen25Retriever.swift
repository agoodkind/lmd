//
//  ColQwen25Retriever.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import Tokenizers

private let log = AppLogger.logger(category: "ColQwen25Retriever")

/// The inputs of the ColQwen2.5 retrieval processor.
enum ColQwen25Input {
  case image(UserInput.Image)
  case query(String)
  case text(String)
}

// MARK: - ColQwen25Embedding

/// An item contains one normalized projection row per token.
struct ColQwen25Embedding: Sendable {
  let vectors: [[Float]]
  var tokenCount: Int { vectors.count }
}

// MARK: - ColQwen25Error

enum ColQwen25Error: Error, Equatable, LocalizedError {
  case checkpoint(String)
  case contextExceeded(count: Int, limit: Int)
  case input(String)
  case invalidOutput
  case outputTooLarge

  var errorDescription: String? {
    switch self {
    case .checkpoint(let message), .input(let message): message
    case let .contextExceeded(count, limit):
      "ColQwen2.5 input has \(count) tokens. The limit is \(limit)."
    case .invalidOutput: "ColQwen2.5 returned an invalid token vector."
    case .outputTooLarge: "The ColQwen2.5 token vectors exceed the output budget."
    }
  }
}

// MARK: - ColQwen25Retriever

actor ColQwen25Retriever {
  private static let imagePrompt =
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>"
  private let model: ColQwen25Model
  private let config: ColQwen25Geometry
  private let processor: Qwen25VLProcessor
  private let tokenizer: any MLXLMCommon.Tokenizer

  static func load(
    configuration: ResolvedModelConfiguration
  ) async throws -> ColQwen25Retriever {
    let directory = configuration.modelDirectory
    let data = try Data(contentsOf: directory.appending(component: "config.json"))
    let media = try Data(contentsOf: directory.appending(component: "preprocessor_config.json"))
    let geometry = try ColQwen25Geometry(configuration: data, preprocessor: media)
    let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
    let backbone = ColQwen25Model(geometry)
    try Task.checkCancellation()
    try await loadWeights(
      modelDirectory: directory,
      model: backbone,
      perLayerQuantization: base.perLayerQuantization,
      weightFileSelection: configuration.weightFileSelection)
    let loader = #huggingFaceTokenizerLoader()
    let vocabulary = try await loader.load(from: configuration.tokenizerDirectory)
    try Task.checkCancellation()
    log.info("colqwen25.loaded width=\(geometry.embeddingWidth, privacy: .public)")
    return ColQwen25Retriever(model: backbone, config: geometry, tokenizer: vocabulary)
  }

  private init(
    model: sending ColQwen25Model,
    config: ColQwen25Geometry,
    tokenizer: any MLXLMCommon.Tokenizer
  ) {
    self.model = model
    self.config = config
    self.tokenizer = tokenizer
    self.processor = Qwen25VLProcessor(config.processor, tokenizer: tokenizer)
  }

  // The actor executes the entire batch without suspension while it uses the model.
  func embed(
    _ inputs: sending [ColQwen25Input],
    maximumOutputBytes: Int = Int.max,
    maximumInputTokens: Int = Int.max
  ) throws -> [ColQwen25Embedding] {
    guard maximumOutputBytes >= 0 else { throw ColQwen25Error.outputTooLarge }
    guard maximumInputTokens > 0 else {
      throw ColQwen25Error.input("Provide a positive ColQwen2.5 input budget.")
    }
    var output: [ColQwen25Embedding] = []
    var remaining = maximumOutputBytes
    let width = config.embeddingWidth
    let scalarBytes = MemoryLayout<Float>.size
    for input in inputs {
      try Task.checkCancellation()
      let prepared = try prepare(input, maximumInputTokens: maximumInputTokens)
      guard prepared.tokens.count <= remaining / scalarBytes / width else {
        throw ColQwen25Error.outputTooLarge
      }
      remaining -= prepared.tokens.count * width * scalarBytes
      try Task.checkCancellation()
      output.append(try model.rows(tokens: prepared.tokens, image: prepared.image))
    }
    try Task.checkCancellation()
    return output
  }

  private func prepare(_ input: ColQwen25Input, maximumInputTokens: Int) throws -> (
    tokens: [Int], image: LMInput.ProcessedImage?
  ) {
    let tokens: [Int]
    let image: LMInput.ProcessedImage?
    switch input {
    case .query(let query):
      let querySuffixLength = 10
      tokens = try textTokens(
        query, suffix: String(repeating: "<|endoftext|>", count: querySuffixLength))
      image = nil
    case .text(let text):
      tokens = try textTokens(text, suffix: "")
      image = nil
    case .image(let source):
      let (pixels, frame) = try processor.preprocess(
        images: [try source.asCIImage()], processing: nil, enforcePixelLimit: true)
      tokens = try QwenVL.replacePaddingTokens(
        in: tokenizer.encode(
          text: ColQwen25Retriever.imagePrompt, addSpecialTokens: false),
        frames: [frame],
        paddingToken: "<|image_pad|>",
        mergeSize: config.backbone.visionConfiguration.spatialMergeSize,
        tokenizer: tokenizer
      )
      let merge = config.backbone.visionConfiguration.spatialMergeSize
      let slots = tokens.filter { $0 == config.backbone.baseConfiguration.imageTokenId }.count
      guard slots == frame.product / (merge * merge) else {
        throw ColQwen25Error.input(
          "ColQwen2.5 image placeholders do not match the image grid.")
      }
      image = .init(pixels: pixels, frames: [frame])
    }
    let text = config.backbone.textConfiguration
    let limit = min(text.maxPositionEmbeddings, maximumInputTokens)
    guard tokens.count <= limit else {
      throw ColQwen25Error.contextExceeded(
        count: tokens.count, limit: limit)
    }
    guard !tokens.isEmpty,
      tokens.allSatisfy({ (0..<text.vocabularySize).contains($0) })
    else {
      throw ColQwen25Error.input("Check the ColQwen2.5 input tokens.")
    }
    return (tokens, image)
  }

  private func textTokens(_ text: String, suffix: String) throws -> [Int] {
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw ColQwen25Error.input("Provide text for ColQwen2.5.")
    }
    let tokens = tokenizer.encode(text: text + suffix, addSpecialTokens: true)
    guard !tokens.contains(config.backbone.baseConfiguration.imageTokenId),
      !tokens.contains(config.backbone.baseConfiguration.videoTokenId)
    else { throw ColQwen25Error.input("Reserved media tokens require an image input.") }
    return tokens
  }
}
