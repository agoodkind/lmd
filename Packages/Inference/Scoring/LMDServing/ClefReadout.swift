//
//  ClefReadout.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//
//  This implementation adapts oMLX 0.8.6rc1 models/clef.py under Apache-2.0.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

/// The owning ModelContainer serializes all access to the head's immutable MLX arrays.
final class ClefReadout: @unchecked Sendable {
  private let owner: ModelContainer
  private let modelID: ObjectIdentifier
  private let head: ClefHead
  private let maximum: Int
  private let width: Int
  private let vocabulary: Int
  private let rows: (MLXArray) -> MLXArray

  private struct TextMetadata: Decodable {
    let maxPositionEmbeddings: Int?

    enum CodingKeys: String, CodingKey {
      case maxPositionEmbeddings = "max_position_embeddings"
    }
  }

  private struct Metadata: Decodable {
    let textConfig: TextMetadata?
    let maxPositionEmbeddings: Int?

    enum CodingKeys: String, CodingKey {
      case textConfig = "text_config"
      case maxPositionEmbeddings = "max_position_embeddings"
    }
  }

  static func loadIfPresent(in container: ModelContainer) async throws -> ClefReadout? {
    try await container.perform { context -> ClefReadout? in
      guard case .directory(let directory) = context.configuration.id else { return nil }
      let settings = directory.appendingPathComponent("joint_head_config.json")
      let tensors = directory.appendingPathComponent("joint_head.safetensors")
      let hasConfig = FileManager.default.fileExists(atPath: settings.path)
      let hasWeights = FileManager.default.fileExists(atPath: tensors.path)
      guard hasConfig || hasWeights else { return nil }
      guard hasConfig, hasWeights else {
        throw ScoringError(
          "model", "Provide both joint_head_config.json and joint_head.safetensors for Clef.")
      }
      guard
        !FileManager.default.fileExists(
          atPath: directory.appendingPathComponent("readout.safetensors").path)
      else { throw ScoringError("model", "Use a single decision head for this checkpoint.") }
      let decoder = JSONDecoder()
      let config = try decoder.decode(ClefHead.Configuration.self, from: Data(contentsOf: settings))
      let modelURL = directory.appendingPathComponent("config.json")
      let metadata = try decoder.decode(Metadata.self, from: Data(contentsOf: modelURL))
      let limit =
        metadata.textConfig?.maxPositionEmbeddings ?? metadata.maxPositionEmbeddings
        ?? ClefPlan.maximumTokens
      guard limit > 0 else { throw ScoringError("model", "Use a positive Clef context length.") }
      return try ClefReadout(
        owner: container,
        model: context.model,
        config: config,
        tensors: tensors,
        maximum: min(limit, ClefPlan.maximumTokens))
    }
  }

  private init(
    owner: ModelContainer,
    model: any LanguageModel,
    config: ClefHead.Configuration,
    tensors: URL,
    maximum: Int
  ) throws {
    self.owner = owner
    self.modelID = ObjectIdentifier(model)
    self.maximum = maximum
    let projection: Linear?
    let embedding: Embedding
    if let text = (model as? Qwen35Model)?.languageModel ?? (model as? Qwen35TextModel) {
      width = text.configuration.hiddenSize
      vocabulary = text.vocabularySize
      projection = text.lmHead
      embedding = text.model.embedTokens
    } else if let vision = model as? MLXVLM.Qwen35 {
      let textConfig = vision.config.textConfiguration
      width = textConfig.hiddenSize
      vocabulary = textConfig.vocabularySize
      let modules = vision.namedModules()
      projection = modules.first { $0.0 == "language_model.lm_head" }?.1 as? Linear
      guard
        let table = modules.first(where: { $0.0 == "language_model.model.embed_tokens" })?.1
          as? Embedding,
        projection != nil || textConfig.tieWordEmbeddings || vision.config.isHeadless
      else { throw ScoringError("model", "Cannot locate the Clef output embeddings.") }
      embedding = table
    } else {
      throw ScoringError("model", "Clef requires a Qwen3.5 text or vision backbone.")
    }
    if let projection {
      rows = Self.outputRows(projection)
    } else {
      rows = { embedding($0) }
    }
    try Task.checkCancellation()
    head = try ClefHead(config: config, weights: loadArrays(url: tensors), hiddenSize: width)
  }

  /// Reuse MLXNN's indexed dequantization for an untied packed output projection.
  static func outputRows(_ projection: Linear) -> (MLXArray) -> MLXArray {
    if let packed = projection as? QuantizedLinear {
      let table = QuantizedEmbedding(
        weight: packed.weight,
        scales: packed.scales,
        biases: packed.biases,
        groupSize: packed.groupSize,
        bits: packed.bits,
        mode: packed.mode,
        globalScale: packed.globalScale)
      return { table($0) }
    }
    return { projection.weight[$0] }
  }

  private func scores(_ plan: ClefPlan, model: any LanguageModel, step: Int) throws -> [[Double]] {
    guard step > 0, plan.tokens.allSatisfy({ (0..<vocabulary).contains($0) }) else {
      throw ScoringError("model", "Check the Clef tokenizer vocabulary and prefill size.")
    }
    let cache = try model.newCache(parameters: nil)
    let ids = MLXArray(plan.tokens)
    var state = LMOutput.State()
    state[mtpEmitFlagKey] = true
    let count = plan.tokens.count
    func capture(_ output: LMOutput, length: Int) throws -> MLXArray {
      guard let next = output.state, let hidden = next[mtpLastHiddenStatesKey],
        hidden.shape == [1, length, width]
      else {
        throw ScoringError("model", "The Qwen3.5 backbone did not return all Clef hidden states.")
      }
      try checkedEval(hidden, cache)
      state = next
      return hidden[0]
    }
    let hidden: MLXArray
    if let image = plan.image {
      // Qwen35 merges the images and computes positions once before chunking the prompt.
      let input = LMInput(text: .init(tokens: ids[.newAxis, 0...]), image: image)
      guard
        case .logits(let output) = try model.prepare(
          input, cache: cache, state: state, prefill: .init(stepSize: step)
        )
      else {
        throw ScoringError("model", "The Clef vision backbone did not prepare the prompt.")
      }
      hidden = try capture(output, length: count)
    } else {
      var chunks = [MLXArray]()
      for start in stride(from: 0, to: count, by: min(step, count)) {
        try Task.checkCancellation()
        let end = start + min(step, count - start)
        let input = LMInput.Text(tokens: ids[.newAxis, start..<end])
        let output = model(input, cache: cache, state: state)
        chunks.append(try capture(output, length: end - start))
      }
      hidden = chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
    }
    let lexical = try plan.fields.map { field in
      try Task.checkCancellation()
      return stacked(field.options.map { rows(ids[$0.span]).mean(axis: 0) })
    }
    return try head.probabilities(hidden: hidden, lexical: lexical, plan: plan)
  }

  func answers(_ data: Data, container: ModelContainer, limit: Int?, step: Int)
    async throws -> Data
  {
    guard container === owner else {
      throw ScoringError("model", "Use the model that loaded this Clef head.")
    }
    return try await owner.perform { context in
      try Task.checkCancellation()
      guard ObjectIdentifier(context.model) == self.modelID else {
        throw ScoringError("model", "Reload the Clef head after replacing its backbone.")
      }
      let plan = try ClefPlan(
        data: data,
        tokenizer: context.tokenizer,
        limit: min(limit ?? self.maximum, self.maximum),
        context: context)
      let scores = try self.scores(plan, model: context.model, step: step)
      try Task.checkCancellation()
      return try plan.response(scores)
    }
  }
}

// MARK: - DecisionScorer

extension DecisionScorer {
  struct ClefContextLimit: Error {}

  func clefAnswers(_ data: Data, container: ModelContainer, readout: ClefReadout) async throws
    -> Data
  {
    try await readout.answers(data, container: container, limit: limit, step: prefillSize)
  }
}
