//
//  LFM3OmniAudioProcessor.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXDecisions
import MLXLMCommon

struct LFM3OmniPreparedAudio {
  let features: MLXArray
  let markup: String
  let tokenIDs: [Int]
}

// MARK: - LFM3OmniAudioProcessor

/// D1 Omni computes the input features for one complete audio clip.
struct LFM3OmniAudioProcessor {
  static let sampleRate = 16_000
  private static let fftSize = 400
  private static let hop = 160
  private static let logFloor: Float = -12
  private static let offset: Float = 4
  private static let divisor: Float = 4

  private struct Configuration: Decodable {
    struct Features: Decodable {
      let featureExtractorType: String
      let featureSize: Int
      let samplingRate: Int
      let nFft: Int
      let winLength: Int
      let hopLength: Int
      let logFloor: Float
      let normalizationOffset: Float
      let normalizationDivisor: Float
      let encoderStride: Int
      let paddingSide: String
      let paddingValue: Float
      let returnAttentionMask: Bool
    }

    let processorClass: String
    let featureExtractor: Features
    let audioToken: String
    let audioMarkers: Bool
    let visionStartToken: String
    let visionEndToken: String
  }

  private let config: Configuration
  private let audioTokenID: Int
  private let vocabulary: Range<Int>
  private let window: [Float]
  private let filters: [Float]

  init(
    checkpoint: LFM3OmniAudioInputConfiguration,
    processor: Data
  ) throws {
    let parsed = try Self.settings(checkpoint: checkpoint, processor: processor)
    self.config = parsed
    audioTokenID = checkpoint.audioTokenID
    vocabulary = 0..<checkpoint.text.vocabularySize
    let half = 0.5
    let turn = Double.pi + Double.pi
    window = (0..<Self.fftSize).map { index in
      Float(half - half * cos(turn * Double(index) / Double(Self.fftSize)))
    }
    filters = SlaneyFilterbank.weights(
      melBins: parsed.featureExtractor.featureSize,
      fftSize: Self.fftSize,
      sampleRate: Self.sampleRate,
      roundTriangleToFloat32: false)
  }

  static func validate(
    checkpoint: LFM3OmniAudioInputConfiguration,
    processor: Data
  ) throws {
    _ = try settings(checkpoint: checkpoint, processor: processor)
  }

  private static func settings(
    checkpoint: LFM3OmniAudioInputConfiguration,
    processor: Data
  )
    throws -> Configuration
  {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let parsed = try decoder.decode(Configuration.self, from: processor)
    let feature = parsed.featureExtractor
    guard parsed.processorClass == "Lfm3OmniProcessor", parsed.audioToken == "<|audio|>",
      parsed.audioMarkers, parsed.visionStartToken == "<|vision_start|>",
      parsed.visionEndToken == "<|vision_end|>",
      feature.featureExtractorType == "Lfm3OmniFeatureExtractor",
      feature.featureSize == checkpoint.audioEncoder.numMelBins,
      feature.samplingRate == Self.sampleRate, feature.nFft == Self.fftSize,
      feature.winLength == Self.fftSize, feature.hopLength == Self.hop,
      feature.logFloor == Self.logFloor, feature.normalizationOffset == Self.offset,
      feature.normalizationDivisor == Self.divisor,
      feature.encoderStride == LFM3OmniAudioInput.featureStride,
      feature.paddingSide == "right", feature.paddingValue == 0, feature.returnAttentionMask
    else {
      throw DecisionError.unsupportedModel(
        "Match the LFM3-Omni audio processor to its checkpoint.")
    }
    return parsed
  }

  static func frameCount(samples: Int) -> Int {
    let tail = max(0, samples - fftSize)
    return 1 + tail / hop + (tail.isMultiple(of: hop) ? 0 : 1)
  }

  func prepare(
    _ waveform: MLXArray,
    sampleRate: Int,
    tokenizer: any Tokenizer,
    maximumPositions: Int
  ) throws -> LFM3OmniPreparedAudio {
    try Task.checkCancellation()
    guard waveform.ndim == 1, waveform.dtype.isFloatingPoint, sampleRate == Self.sampleRate
    else {
      throw DecisionError.invalidAudio("Provide a mono floating-point waveform at 16 kHz.")
    }
    let frames = Self.frameCount(samples: waveform.dim(0))
    let positions = LFM3OmniAudioInput.audioPositions(forFrames: frames)
    let markers = 2
    let spanLength = positions + markers
    guard spanLength <= maximumPositions else {
      throw DecisionError.mediaTooLong(positions: spanLength, maximum: maximumPositions)
    }
    let markup =
      config.visionStartToken + String(repeating: config.audioToken, count: positions)
      + config.visionEndToken
    let tokens = try span(
      markup: markup,
      audioPositions: positions,
      tokenizer: tokenizer)
    let features = try makeFeatures(waveform, frames: frames)
    return LFM3OmniPreparedAudio(features: features, markup: markup, tokenIDs: tokens)
  }

  func validate(tokenizer: any Tokenizer) throws {
    let markup = config.visionStartToken + config.audioToken + config.visionEndToken
    _ = try span(
      markup: markup,
      audioPositions: 1,
      tokenizer: tokenizer)
  }

  private func span(
    markup: String,
    audioPositions: Int,
    tokenizer: any Tokenizer
  ) throws -> [Int] {
    let markerCount = 3
    guard let start = tokenizer.convertTokenToId(config.visionStartToken),
      let end = tokenizer.convertTokenToId(config.visionEndToken),
      tokenizer.convertTokenToId(config.audioToken) == audioTokenID,
      Set([start, end, audioTokenID]).count == markerCount,
      [start, end, audioTokenID].allSatisfy({ marker in
        vocabulary.contains(marker) && marker != tokenizer.unknownTokenId
      })
    else { throw DecisionError.missingToken("Check the LFM3-Omni audio span token IDs.") }
    let expected = [start] + Array(repeating: audioTokenID, count: audioPositions) + [end]
    guard tokenizer.encode(text: markup, addSpecialTokens: false) == expected else {
      throw DecisionError.missingToken(
        "The LFM3-Omni tokenizer must preserve the expanded audio span.")
    }
    return expected
  }

  private func makeFeatures(_ waveform: MLXArray, frames: Int) throws -> MLXArray {
    let paddedLength = (frames - 1) * Self.hop + Self.fftSize
    let signal: MLXArray
    if waveform.size == 0 {
      signal = MLXArray.zeros([paddedLength])
    } else {
      let samples = waveform.asType(.float32)
      guard all(isFinite(samples)).item(Bool.self) else {
        throw DecisionError.invalidAudio("Provide finite LFM3-Omni waveform samples.")
      }
      signal = padded(samples, widths: [IntOrPair((0, paddedLength - samples.size))])
    }
    let windows = asStrided(signal, [frames, Self.fftSize], strides: [Self.hop, 1])
    let power = abs(MLXFFT.rfft(windows * MLXArray(window), axis: -1)).square()
    let parts = 2
    let bank = MLXArray(filters, [config.featureExtractor.featureSize, Self.fftSize / parts + 1])
    let mel = matmul(bank, power.transposed())
    let normalized = (maximum(log10(mel), Self.logFloor) + Self.offset) / Self.divisor
    try Task.checkCancellation()
    return normalized
  }
}
