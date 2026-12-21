//
//  Qwen3OmniWaveformProcessor.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXDecisions
import MLXLMCommon

/// Qwen3 Omni uses Whisper features to represent each audio clip.
struct Qwen3OmniWaveformProcessor: Sendable {
  static let sampleRate = 16_000
  static let fftSize = 400
  static let hopLength = 160

  private static let halfWindow = 200
  private let melBins: Int
  private let maximumSamples: Int
  private let filterbank: [Float]
  private let window: [Float]

  init(melBins: Int, maximumSamples: Int) throws {
    guard melBins > 0, melBins <= Self.halfWindow + 1,
      maximumSamples > Self.halfWindow,
      maximumSamples <= Int(Int32.max) - Self.fftSize,
      maximumSamples.isMultiple(of: Self.hopLength)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Qwen3 Omni audio feature geometry."
      )
    }
    self.melBins = melBins
    self.maximumSamples = maximumSamples
    filterbank = D1OmniMelFrontend.slaneyFilterbank(
      melBins: melBins,
      fftSize: Self.fftSize,
      roundTriangleToFloat32: false
    )
    let amplitude = 0.5
    let period = Double.pi + Double.pi
    window = (0..<Self.fftSize).map { index in
      Float(amplitude - amplitude * cos(period * Double(index) / Double(Self.fftSize)))
    }
  }

  func callAsFunction(_ audio: UserInput.Audio) async throws -> MaterializedArray {
    var processing = UserInput.AudioProcessing()
    processing.sampleRate = Double(Self.sampleRate)
    let waveform = try await audio.asMLXArray(processing: processing)
    return try features(from: waveform).materialized()
  }

  func features(from waveform: MLXArray) throws -> MLXArray {
    try Task.checkCancellation()
    guard waveform.ndim == 1, waveform.size > 0, waveform.dtype.isFloatingPoint else {
      throw ModelFactoryError.invalidConfiguration("Provide mono Qwen3 Omni audio samples.")
    }
    let count = min(waveform.size, maximumSamples)
    let samples = waveform[..<count].asType(.float32)
    guard all(isFinite(samples)).item(Bool.self) else {
      throw ModelFactoryError.invalidConfiguration("Provide finite Qwen3 Omni audio samples.")
    }

    let zeroPadded = padded(samples, widths: [IntOrPair((0, maximumSamples - count))])
    let half = Self.halfWindow
    let leading = MLXArray((1...half).reversed().map(Int32.init))
    let trailing = MLXArray(
      ((maximumSamples - half - 1)..<(maximumSamples - 1)).reversed().map(Int32.init)
    )
    let reflected = concatenated([
      take(zeroPadded, leading, axis: 0),
      zeroPadded,
      take(zeroPadded, trailing, axis: 0),
    ])
    let frames = asStrided(
      reflected,
      [maximumSamples / Self.hopLength, Self.fftSize],
      strides: [Self.hopLength, 1]
    )
    let power = abs(MLXFFT.rfft(frames * MLXArray(window), axis: -1)).square()
    let filters = MLXArray(filterbank, [melBins, half + 1])
    let mel = matmul(filters, power.transposed())
    let floor: Float = 1e-10
    let range: Float = 8
    let scale: Float = 4
    let logged = log10(maximum(mel, floor))
    let normalized = (maximum(logged, max(logged) - range) + scale) / scale

    let validFrames = 1 + (count - 1) / Self.hopLength
    try Task.checkCancellation()
    return normalized[0..., ..<validFrames]
  }
}
