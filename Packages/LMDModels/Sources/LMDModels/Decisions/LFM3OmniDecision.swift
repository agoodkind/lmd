//
//  LFM3OmniDecision.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXDecisions
import MLXLMCommon
import MLXNN

final class LFM3OmniDecision: Module, DecisionModel {
  private struct Configuration: Decodable {
    let text: LFM3Configuration
    let audioTokenID: Int

    enum CodingKeys: String, CodingKey {
      case text = "text_config"
      case audioTokenID = "audio_token_id"
    }
  }

  private let config: Configuration
  private let settings: D1SetSettings
  private let calibration: D1Calibration
  private let specialTokens: [String]
  private let processor: LFM3OmniAudioProcessor
  @ModuleInfo(key: "language_model") private var decoder: LFM3ModelInner
  @ModuleInfo private var audio: LFM3OmniAudioInput

  init(
    configuration: Data,
    processor: Data,
    settings: D1SetSettings,
    calibration: D1Calibration,
    specialTokens: [String]
  ) throws {
    let metadata = try JSONDecoder().decode(Configuration.self, from: configuration)
    let audioInput = try LFM3OmniAudioInput(configuration: configuration)
    self.config = metadata
    self.settings = settings
    self.calibration = calibration
    self.specialTokens = specialTokens
    self.processor = try audioInput.processor(configuration: processor)
    _decoder.wrappedValue = LFM3ModelInner(metadata.text)
    _audio.wrappedValue = audioInput
  }

  var excludedCheckpointNamespaces: [String] {
    [
      "lm_head", "model.vision_tower", "model.multi_modal_projector",
      "model.codebook_embedding", "model.depth_decoder",
    ]
  }

  var decisionCapabilities: DecisionCapabilities {
    let maximumScoreLevels = 10
    return DecisionCapabilities(
      questionKinds: [.choice, .score, .bool],
      media: [.audio],
      maximumScoreLevels: maximumScoreLevels)
  }

  func validate(tokenizer: any Tokenizer) throws {
    try LFM3ModelInner.validate(tokenizer: tokenizer)
    try processor.validate(tokenizer: tokenizer)
  }

  func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    guard checkpoint.perLayerQuantization == nil else {
      throw DecisionError.unsupportedModel(
        "Use the original floating-point LFM3-Omni checkpoint.")
    }
    let convolutionRank = 3
    let kernelAxis = 2
    let audioTensors = try audio.checkpointTensors(checkpoint.weights)
    var weights = [String: MLXArray]()
    for (key, tensor) in checkpoint.weights {
      if key.hasPrefix("model.audio_encoder.") || key.hasPrefix("model.audio_projector.") {
        continue
      }
      guard key.hasPrefix("model.language_model."),
        [.float32, .float16, .bfloat16].contains(tensor.dtype)
      else { throw DecisionError.unsupportedModel("Unexpected LFM3-Omni tensor \(key).") }
      weights[String(key.dropFirst("model.".count))] =
        key.hasSuffix(".conv.conv.weight") && tensor.ndim == convolutionRank
        ? tensor.transposed(0, kernelAxis, 1) : tensor
    }
    for (key, tensor) in audioTensors { weights["audio." + key] = tensor }
    let expected = parameters().flattened()
    guard Set(weights.keys) == Set(expected.map(\.0)),
      expected.allSatisfy({ key, tensor in
        weights[key]?.shape == tensor.shape
      })
    else {
      throw DecisionError.unsupportedModel(
        "Match the LFM3-Omni text and audio tensor shapes.")
    }
    var checkpoint = checkpoint
    checkpoint.weights = weights
    return checkpoint
  }

  func decisionProbabilities(
    _ request: consuming DecisionRequest,
    tokenizer: any Tokenizer,
    options: DecisionExecutionOptions
  ) async throws -> DecisionProbabilities {
    let limit = min(
      options.maximumInputTokens ?? Int.max, config.text.maxPositionEmbeddings ?? Int.max)
    let clip: LFM3OmniPreparedAudio?
    if let source = request.audio {
      clip = try await prepareAudio(
        source,
        tokenizer: tokenizer,
        limit: limit)
    } else {
      clip = nil
    }
    var probabilities = [[Double]]()
    var tokens = 0
    for start in stride(from: 0, to: request.questions.count, by: settings.groupSize) {
      try Task.checkCancellation()
      let end = min(start + settings.groupSize, request.questions.count)
      let row = try D1SetPrompt(
        state: request.state,
        media: clip?.markup ?? "",
        questions: request.questions[start..<end],
        tokenizer: tokenizer,
        settings: settings,
        calibration: calibration,
        specialTokens: specialTokens,
        limit: limit)
      let vocabulary = 0..<config.text.vocabularySize
      guard row.tokens.allSatisfy(vocabulary.contains),
        row.slots.allSatisfy({ $0.forms.joined().allSatisfy(vocabulary.contains) })
      else { throw DecisionError.missingToken("D1 token ID outside the model vocabulary.") }

      var embeddings = decoder.embed(MLXArray(row.tokens).expandedDimensions(axis: 0))
      if let clip {
        embeddings = try audio.inserting(
          clip,
          into: embeddings,
          tokens: row.tokens,
          groups: row.groups.map(Int.init),
          budget: options.tokenBudget)
      } else if row.tokens.contains(config.audioTokenID) {
        throw DecisionError.invalidAudio(
          "Provide audio for the reserved LFM3-Omni state tokens.")
      }
      let hidden = try LFM3Decision.encode(
        row,
        embeddings: embeddings,
        decoder: decoder,
        configuration: config.text,
        budget: options.tokenBudget)
      probabilities += try LFM3Decision.read(
        hidden,
        slots: row.slots,
        decoder: decoder)
      tokens += row.tokens.count
    }
    return DecisionProbabilities(probabilities: probabilities, inputTokens: tokens)
  }

  private func prepareAudio(
    _ source: UserInput.Audio,
    tokenizer: any Tokenizer,
    limit: Int
  ) async throws -> LFM3OmniPreparedAudio {
    let waveform: MLXArray
    do {
      var processing = UserInput.AudioProcessing()
      processing.sampleRate = Double(LFM3OmniAudioProcessor.sampleRate)
      waveform = try await source.asMLXArray(processing: processing)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      throw DecisionError.invalidAudio("Decode one readable LFM3-Omni audio clip.")
    }
    guard waveform.size > 0 else {
      throw DecisionError.invalidAudio("Provide a nonempty audio clip.")
    }
    let samples =
      waveform.dtype == .int16 ? waveform.asType(.float32) / -Float(Int16.min) : waveform
    do {
      return try processor.prepare(
        samples,
        sampleRate: LFM3OmniAudioProcessor.sampleRate,
        tokenizer: tokenizer,
        maximumPositions: limit)
    } catch let DecisionError.mediaTooLong(count, maximum) {
      throw DecisionError.inputTooLong(positions: count, maximum: maximum)
    }
  }
}
