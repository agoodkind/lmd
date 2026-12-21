//
//  D1OmniAudioAdmission.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXDecisions
import MLXLLM
import MLXLMCommon

/// LMD checks the encoder dimensions before reserving memory for an audio question.
public struct D1OmniAudioAdmission: Sendable {
  public let text: LFM3Configuration
  public let contextLength: Int
  public let questionGroupSize: Int
  public let audioTokenID: Int
  public let melBins: Int
  public let convolutionChannels: Int
  public let encoderWidth: Int
  public let encoderLayers: Int
  public let encoderHeads: Int
  public let encoderIntermediate: Int
  public let encoderWindow: Int
  public let maximumAudioFrames: Int
  public let maximumAudioPositions: Int

  public static func inspect(configuration: Data, directory: URL) throws -> Self? {
    struct Metadata: Decodable {
      let text: LFM3Configuration

      enum CodingKeys: String, CodingKey { case text = "text_config" }
    }
    let decoder = JSONDecoder.json5()
    let descriptor = try decoder.decode(DecisionDescriptor.self, from: configuration)
    guard descriptor.architecture == .lfm3Omni, let settings = descriptor.settings else {
      return nil
    }
    let metadata = try decoder.decode(Metadata.self, from: configuration)
    let base = try decoder.decode(BaseConfiguration.self, from: configuration)
    guard base.perLayerQuantization == nil,
      let limit = metadata.text.maxPositionEmbeddings
    else {
      throw DecisionError.unsupportedModel(
        "Use a floating-point LFM3-Omni checkpoint with a context limit.")
    }
    let checkpoint = try decoder.decode(
      LFM3OmniAudioInputConfiguration.self, from: configuration)
    _ = try LFM3OmniAudioInput.flattenedWidth(configuration: checkpoint)
    let encoder = checkpoint.audioEncoder
    let geometry = try LFM2EmbeddedEncoder.geometry(
      encoder.textConfig, width: encoder.hiddenSize)
    let processor = try Data(
      contentsOf: directory.appendingPathComponent("processor_config.json"),
      options: .mappedIfSafe)
    try LFM3OmniAudioProcessor.validate(checkpoint: checkpoint, processor: processor)
    // System One accepts one clip of up to 30 seconds per request.
    let duration = 30
    let frames = LFM3OmniAudioProcessor.frameCount(
      samples: LFM3OmniAudioProcessor.sampleRate * duration)
    return Self(
      text: metadata.text,
      contextLength: limit,
      questionGroupSize: settings.groupSize,
      audioTokenID: checkpoint.audioTokenID,
      melBins: encoder.numMelBins,
      convolutionChannels: encoder.convChannels,
      encoderWidth: encoder.hiddenSize,
      encoderLayers: geometry.layers,
      encoderHeads: geometry.heads,
      encoderIntermediate: geometry.intermediate,
      encoderWindow: encoder.slidingWindow,
      maximumAudioFrames: frames,
      maximumAudioPositions: LFM3OmniAudioInput.audioPositions(forFrames: frames))
  }
}
