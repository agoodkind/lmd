//
//  GraniteCTCCheckpoint.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXAudioSTT
import SwiftLMCore

private let log = AppLogger.logger(category: "GraniteCTCCheckpoint")

public enum LocalTranscriptionCheckpoint: Sendable {
  case granite(GraniteCTCCheckpoint)
  case whisper(WhisperCheckpoint)

  public init(model: ModelDescriptor, roots: [String], input: AudioTranscription.Input) throws {
    try Task.checkCancellation()
    let directory = URL(fileURLWithPath: model.path, isDirectory: true).resolvingSymlinksInPath()
    let declaration: ModelType
    do {
      try checkSpeechCheckpointPaths(directory, roots: roots)
      let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
      declaration = try JSONDecoder().decode(ModelType.self, from: data)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.debug(
        "speech.checkpoint_unreadable kind=\(String(reflecting: type(of: error)), privacy: .public)"
      )
      throw AudioTranscription.Failure.invalid("Select a readable local transcription checkpoint.")
    }
    if declaration.modelType == "granite_speech5_ctc" {
      self = .granite(try GraniteCTCCheckpoint(directory: directory, model: model, input: input))
    } else {
      self = .whisper(try WhisperCheckpoint(model: model, roots: roots, input: input))
    }
  }

  private struct ModelType: Decodable {
    let modelType: String?

    enum CodingKeys: String, CodingKey { case modelType = "model_type" }
  }
}

// MARK: - GraniteCTCCheckpoint

public struct GraniteCTCCheckpoint: Codable, Equatable, Sendable {
  public let directory: URL
  public let modelID: String
  public let samples: Int
  public let reservation: Int64

  private typealias Failure = AudioTranscription.Failure

  init(directory: URL, model: ModelDescriptor, input: AudioTranscription.Input) throws {
    if let language = input.language,
      Locale(identifier: language).language.languageCode?.identifier != "en"
    {
      throw Failure.invalid("Select English for Granite TurboCTC.")
    }
    let metadata: (config: GraniteSpeech5CTCConfig, weightBytes: Int64)
    do {
      metadata = try GraniteSpeech5CTCModel.validateDirectory(directory)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.debug(
        "speech.invalid_granite_checkpoint kind=\(String(reflecting: type(of: error)), privacy: .public)"
      )
      throw Failure.invalid(
        "Select a local Granite TurboCTC checkpoint with config, tokenizer, and weights.")
    }
    let recording = try AudioRecording(input)
    defer { recording.remove() }
    let audio = try recording.open()
    samples = try AudioRecording.sampleCount(
      frames: audio.length, rate: audio.processingFormat.sampleRate)
    self.directory = directory
    modelID = model.slug ?? model.id
    reservation = try Self.bytes(
      config: metadata.config, storage: metadata.weightBytes, samples: samples)
  }

  static func bytes(config: GraniteSpeech5CTCConfig, storage: Int64, samples: Int) throws -> Int64 {
    let encoder = config.encoderConfig
    let frames = Int128(try config.featureFrameCount(samples: samples))
    let width = Int128(encoder.hiddenSize)
    let expanded = width * Int128(encoder.convExpansionFactor)
    let layers = Int128(encoder.numHiddenLayers)
    let vocabulary = Int128(config.vocabSize)
    let mel = Int128(encoder.numMelBins)
    let context = Int128(encoder.contextSize)
    let heads = Int128(encoder.numAttentionHeads)
    let headWidth = Int128(encoder.headDim)
    let hidden = Int128(encoder.intermediateSize)
    let relativePositions = Constants.pair * Int128(encoder.maxPositionEmbeddings) + 1
    let paddedFrames = ((frames + context - 1) / context) * context

    let projectionWeights =
      Constants.attentionProjections * width * width + width + relativePositions * headWidth
    let feedForwardWeights =
      Constants.feedForwardProjections * width * hidden + Constants.pair * (width + hidden)
    let convolutionWeights =
      Constants.convProjections * width * expanded + Int128(encoder.convKernelSize) * expanded
      + Constants.convNormScalars * expanded + width
    let layerNormWeights = Constants.layerNormScalars * width
    let parameters =
      layers * (projectionWeights + feedForwardWeights + convolutionWeights + layerNormWeights)
      + Constants.featuresPerMel * mel * width + width + Constants.pair * width * vocabulary
      + vocabulary + width

    let attention =
      Constants.scoreBuffers * heads * paddedFrames * context
      + Constants.pair * context * context * headWidth
    let activations =
      Constants.hiddenBuffers * paddedFrames * width + Constants.feedForwardBuffers * frames
      * hidden
      + Constants.convolutionBuffers * frames * expanded
    let logits = Constants.logitBuffers * frames * vocabulary
    let spectral =
      Constants.pair * frames
      * (Constants.spectralBuffers * Constants.fftWidth + Constants.melBuffers * mel)
      + Constants.frequencyBins * mel
    let audio =
      Constants.waveformBuffers * max(Int128(samples), frames * Constants.samplesPerFrame)
      + Int128(RealtimeSpeech.sampleRate)
    // Full-buffer graphs can retain intermediates from multiple layers until evaluation.
    let scalars =
      Constants.pair * parameters + layers * (attention + activations) + logits + spectral + audio
    let total = Int128(storage) + Int128(MemoryLayout<Float>.stride) * scalars
    guard storage > 0, let bytes = Int64(exactly: total), bytes > 0 else {
      throw Failure.invalid("Check the Granite weights and recording dimensions.")
    }
    return bytes
  }

  private enum Constants {
    static let pair: Int128 = 2
    static let attentionProjections: Int128 = 4
    static let feedForwardProjections: Int128 = 4
    static let convProjections: Int128 = 3
    static let convNormScalars: Int128 = 6
    static let layerNormScalars: Int128 = 10
    static let featuresPerMel: Int128 = 4
    static let scoreBuffers: Int128 = 4
    static let hiddenBuffers: Int128 = 16
    static let feedForwardBuffers: Int128 = 4
    static let convolutionBuffers: Int128 = 8
    static let logitBuffers: Int128 = 4
    static let spectralBuffers: Int128 = 8
    static let fftWidth: Int128 = 512
    static let frequencyBins: Int128 = 257
    static let melBuffers: Int128 = 12
    static let waveformBuffers: Int128 = 3
    static let samplesPerFrame: Int128 = 320
  }
}
