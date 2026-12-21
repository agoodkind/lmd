//
//  WhisperCheckpoint.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXAudioSTT
import SwiftLMCore

private let log = AppLogger.logger(category: "WhisperCheckpoint")

public struct WhisperCheckpoint: Codable, Equatable, Sendable {
  public let directory: URL
  public let modelID: String
  public let samples: Int
  public let reservation: Int64

  private typealias Failure = AudioTranscription.Failure

  public init(model: ModelDescriptor, roots: [String], input: AudioTranscription.Input) throws {
    let local = try Self.local(model: model, roots: roots)
    let recording = try AudioRecording(input)
    defer { recording.remove() }
    let audio = try recording.open()
    let sampleCount = try AudioRecording.sampleCount(
      frames: audio.length, rate: audio.processingFormat.sampleRate)
    try self.init(
      model: model, directory: local.directory, config: local.config, samples: sampleCount)
  }

  public static func realtime(model: ModelDescriptor, roots: [String]) throws -> Self {
    let local = try Self.local(model: model, roots: roots)
    return try Self(
      model: model,
      directory: local.directory,
      config: local.config,
      samples: RealtimeSpeech.whisperWindowSamples)
  }

  private init(model: ModelDescriptor, directory: URL, config: WhisperConfig, samples: Int) throws {
    self.directory = directory
    modelID = model.slug ?? model.id
    self.samples = samples
    reservation = try Self.bytes(config: config, storage: model.sizeBytes, samples: samples)
  }

  private static func local(
    model: ModelDescriptor, roots: [String]
  ) throws -> (directory: URL, config: WhisperConfig) {
    try Task.checkCancellation()
    let folder = URL(fileURLWithPath: model.path, isDirectory: true).resolvingSymlinksInPath()
    do {
      try checkSpeechCheckpointPaths(folder, roots: roots)
      return (folder, try WhisperModel.validateDirectory(folder))
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.debug(
        "speech.invalid_checkpoint kind=\(String(reflecting: type(of: error)), privacy: .public)")
      throw Failure.invalid(
        "Select a local Whisper checkpoint with config.json, generation_config.json, "
          + "tokenizer.json, tokenizer_config.json and safetensors.")
    }
  }

  static func bytes(config: WhisperConfig, storage: Int64, samples: Int) throws -> Int64 {
    guard config.encoderFfnDim <= Int32.max, config.decoderFfnDim <= Int32.max else {
      throw Failure.invalid("Check the Whisper feed-forward dimensions.")
    }
    let width = Int128(config.dModel)
    let source = Int128(config.maxSourcePositions)
    let target = Int128(config.maxTargetPositions)
    let vocabulary = Int128(config.vocabSize)
    let mel = Int128(config.numMelBins)
    let encoder = Int128(config.encoderLayers)
    let decoder = Int128(config.decoderLayers)
    let input = Int128(config.encoderFfnDim)
    let output = Int128(config.decoderFfnDim)
    let pair: Int128 = 2
    let projections: Int128 = 4
    let kernel: Int128 = 3
    let scalar = Int128(MemoryLayout<Float>.stride)
    // Initialization can overlap the mapped checkpoint with the native FP32 parameters.
    let attention = projections * width * width
    let enc = encoder * (attention + pair * width * input)
    let dec = decoder * (pair * attention + pair * width * output)
    let embeddings = (vocabulary + source + target) * width + kernel * width * (mel + width)
    // Whisper seeks inside one encoder window while retaining the complete recording.
    let scores = Int128(config.encoderAttentionHeads) * source * source
    let keysAndValues = pair * decoder * (source + target) * width
    let activations = max(source * input, target * output, target * vocabulary)
    let audio = pair * Int128(samples) + Int128(RealtimeSpeech.sampleRate) + pair * source * mel
    let parameters = enc + dec + embeddings
    let workspace = scores + keysAndValues + activations + audio
    let total = Int128(storage) + scalar * (parameters + workspace)
    guard storage > 0, samples > 0, let bytes = Int64(exactly: total), bytes > 0 else {
      throw Failure.invalid("Check the Whisper weights and recording dimensions.")
    }
    return bytes
  }
}

// Hugging Face snapshot links can refer to sibling blobs under a configured model root.
func checkSpeechCheckpointPaths(_ folder: URL, roots: [String]) throws {
  let allowed = roots.map { root in
    URL(fileURLWithPath: root, isDirectory: true).resolvingSymlinksInPath().pathComponents
  }
  func verify(_ file: URL) throws {
    let path = file.resolvingSymlinksInPath().pathComponents
    guard allowed.contains(where: { path.count > $0.count && path.starts(with: $0) }) else {
      throw AudioTranscription.Failure.invalid(
        "Install the transcription checkpoint under a configured model root.")
    }
  }
  try verify(folder)
  let files = try FileManager.default.contentsOfDirectory(
    at: folder, includingPropertiesForKeys: nil)
  for file in files
  where ["safetensors", "json"].contains(file.pathExtension.lowercased()) {
    try verify(file)
  }
}
