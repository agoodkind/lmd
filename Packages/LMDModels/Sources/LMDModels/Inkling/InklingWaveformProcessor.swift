//
//  InklingWaveformProcessor.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXVLM

private let defaultMelBins = 80
private let defaultRate = 16_000
private let defaultDuration = 0.05
private let defaultMultiplier: Double = 2
private let defaultChunk = 1_024
private let durationTolerance = 1e-6
private let minimumSampleRate = 2
private let minimumBuckets = 2
private let minimumFFT = 2
private let spectrumDivisor = 2
private let windowAmplitude = 0.5
private let fullTurn: Double = 2
private let twoCenters: Double = 2
private let matrixRank = 2
private let magnitudeFloor = 1e-10
private let linearRange = 200.0
private let linearBins: Double = 3
private let logRatio = 6.4
private let logBins: Double = 27
private let nyquistDivisor: Double = 2
private let triangleAreaFactor: Double = 2
private let edgeSpan = 2

struct InklingWaveformConfiguration: Decodable {
  let melBins: Int
  let sampleRate: Int
  let tokenDuration: Double
  let windowMultiplier: Double
  let fftSize: Int?
  let hopLength: Int?
  let windowSize: Int?
  let frameChunk: Int

  enum CodingKeys: String, CodingKey {
    case melBins = "feature_size"
    case sampleRate = "sampling_rate"
    case tokenDuration = "audio_token_duration_s"
    case windowMultiplier = "window_size_multiplier"
    case fftSize = "n_fft"
    case hopLength = "hop_length"
    case windowSize = "window_size"
    case frameChunk = "max_frames_per_chunk"
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    melBins = try values.decodeIfPresent(Int.self, forKey: .melBins) ?? defaultMelBins
    sampleRate = try values.decodeIfPresent(Int.self, forKey: .sampleRate) ?? defaultRate
    tokenDuration =
      try values.decodeIfPresent(Double.self, forKey: .tokenDuration) ?? defaultDuration
    windowMultiplier =
      try values.decodeIfPresent(Double.self, forKey: .windowMultiplier) ?? defaultMultiplier
    fftSize = try values.decodeIfPresent(Int.self, forKey: .fftSize)
    hopLength = try values.decodeIfPresent(Int.self, forKey: .hopLength)
    windowSize = try values.decodeIfPresent(Int.self, forKey: .windowSize)
    frameChunk = try values.decodeIfPresent(Int.self, forKey: .frameChunk) ?? defaultChunk
  }
}

// MARK: - InklingWaveformProcessor

/// Periodic Hann magnitude STFT, Slaney log-mel, then nearest dMel bucket.
struct InklingWaveformProcessor: Sendable {
  let sampleRate: Int
  let hop: Int
  private let fftSize: Int
  private let frameChunk: Int
  private let melBins: Int
  private let filters: [Float]
  private let window: [Float]
  private let boundaries: [Float]

  init(
    _ settings: InklingWaveformConfiguration,
    tower: InklingAudioConfiguration,
    minimum: Double,
    maximum: Double
  ) throws {
    func samples(_ seconds: Double) throws -> Int {
      let exact = seconds * Double(settings.sampleRate)
      let rounded = exact.rounded()
      guard let count = Int(exactly: rounded), count > 0, abs(exact - rounded) <= durationTolerance
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Inkling audio durations must yield whole sample counts.")
      }
      return count
    }
    let defaultHop = try samples(settings.tokenDuration)
    let defaultWindow = try samples(settings.tokenDuration * settings.windowMultiplier)
    let strideSize = settings.hopLength ?? defaultHop
    let length = settings.windowSize ?? defaultWindow
    let fft = settings.fftSize ?? length
    guard settings.sampleRate >= minimumSampleRate, settings.melBins > 0,
      settings.melBins == tower.melBins,
      tower.bucketCount >= minimumBuckets, settings.frameChunk > 0, strideSize > 0, length > 0,
      fft >= max(minimumFFT, strideSize, length), fft < Int32.max,
      settings.melBins <= Int(Int32.max) / (fft / spectrumDivisor + 1),
      minimum.isFinite, maximum.isFinite, minimum < maximum,
      Float(minimum).isFinite, Float(maximum).isFinite
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Inkling waveform and dMel dimensions.")
    }
    sampleRate = settings.sampleRate
    self.hop = strideSize
    fftSize = fft
    frameChunk = settings.frameChunk
    let coefficients = (0..<length).map { index in
      Float(windowAmplitude * (1 - cos(fullTurn * Double.pi * Double(index) / Double(length))))
    }
    let left = (fft - length) / spectrumDivisor
    window =
      Array(repeating: 0, count: left) + coefficients
      + Array(repeating: 0, count: fft - length - left)
    melBins = settings.melBins
    filters = Self.slaney(sampleRate: sampleRate, fftSize: fft, melBins: settings.melBins)
    let step = (maximum - minimum) / Double(tower.bucketCount - 1)
    var centers = (0..<tower.bucketCount).map { minimum + Double($0) * step }
    centers[centers.count - 1] = maximum
    boundaries = zip(centers, centers.dropFirst()).map { first, second in
      let midpoint = (first + second) / twoCenters
      let rounded = Float(midpoint)
      return Double(rounded) > midpoint ? rounded.nextDown : rounded
    }
  }

  func frameCount(samples: Int) throws -> Int {
    guard samples > 0, samples <= Int(Int32.max) - fftSize else {
      throw VLMError.processing("Check the number of Inkling waveform samples.")
    }
    return (samples - 1) / hop + 1
  }

  /// File sources use the shared mono resampler. Array sources already use the configured rate.
  nonisolated(nonsending) func waveform(_ audio: UserInput.Audio) async throws -> MLXArray {
    var processing = UserInput.AudioProcessing()
    processing.sampleRate = Double(sampleRate)
    processing.channels = 1
    return try await audio.asMLXArray(processing: processing)
  }

  func buckets(_ samples: MLXArray) throws -> MLXArray {
    let mel = try logMel(samples)
    var result = MLXArray.zeros(mel.shape, dtype: .int32)
    for boundary in boundaries { result += (mel .> boundary).asType(.int32) }
    return result
  }

  func logMel(_ samples: MLXArray) throws -> MLXArray {
    guard samples.ndim == 1 || samples.ndim == matrixRank, samples.size > 0,
      samples.dtype.isFloatingPoint, !samples.dtype.isComplex
    else {
      throw VLMError.processing(
        "Provide an Inkling waveform with samples and optional channels.")
    }
    let floats = samples.asType(.float32)
    let mono = samples.ndim == matrixRank ? floats.mean(axis: -1) : floats
    let count = try frameCount(samples: mono.dim(0))
    guard isFinite(mono).all().item(Bool.self) else {
      throw VLMError.processing("Inkling waveform samples must be finite.")
    }
    let left = fftSize - hop
    let right = (hop - mono.dim(0) % hop) % hop
    let padded = concatenateWaveform(mono, left: left, right: right)
    let floor = MLXArray(Float(magnitudeFloor))
    let melFilters = MLXArray(filters, [melBins, fftSize / spectrumDivisor + 1])
    let hann = MLXArray(window)
    let melProjection = vmap(
      { arrays in
        [matmul(arrays[1], arrays[0])]
      }, inAxes: [0, nil] as [Int?])
    var chunks: [MLXArray] = []
    for first in stride(from: 0, to: count, by: frameChunk) {
      let rows = min(frameChunk, count - first)
      let firstSample = first * hop
      let lastSample = firstSample + (rows - 1) * hop + fftSize
      let segment = padded[firstSample..<lastSample]
      let frames = asStrided(segment, [rows, fftSize], strides: [hop, 1])
      let magnitudes = maximum(abs(MLXFFT.rfft(frames * hann, axis: -1)), floor)
      let mel = melProjection([melFilters, magnitudes])[0].transposed()
      let features = log10(maximum(mel, floor))
      try MLX.checkedEval(features)
      chunks.append(features)
    }
    return chunks.count == 1 ? chunks[0] : concatenated(chunks)
  }

  private func concatenateWaveform(_ mono: MLXArray, left: Int, right: Int) -> MLXArray {
    concatenated([MLXArray.zeros([left]), mono, MLXArray.zeros([right])])
  }

  private static func slaney(sampleRate: Int, fftSize: Int, melBins: Int) -> [Float] {
    let linearStep = linearRange / linearBins
    let transitionHz = 1_000.0
    let transitionMel = transitionHz / linearStep
    let logStep = log(logRatio) / logBins
    let nyquist = Double(sampleRate) / nyquistDivisor
    let highMel =
      nyquist >= transitionHz
      ? transitionMel + log(nyquist / transitionHz) / logStep : nyquist / linearStep
    let melStep = highMel / Double(melBins + 1)
    let edges = (0...melBins + 1).map { index in
      let mel = index == melBins + 1 ? highMel : Double(index) * melStep
      return mel >= transitionMel
        ? transitionHz * exp(logStep * (mel - transitionMel)) : linearStep * mel
    }
    let bins = fftSize / spectrumDivisor + 1
    let frequencyStep = Double(sampleRate / spectrumDivisor) / Double(bins - 1)
    var result: [Float] = []
    result.reserveCapacity(melBins * bins)
    for bin in 0..<melBins {
      let normalization = triangleAreaFactor / (edges[bin + edgeSpan] - edges[bin])
      for frequency in 0..<bins {
        let hz = Double(frequency) * frequencyStep
        let lower = (hz - edges[bin]) / (edges[bin + 1] - edges[bin])
        let upper = (edges[bin + edgeSpan] - hz) / (edges[bin + edgeSpan] - edges[bin + 1])
        result.append(Float(normalization * max(0, min(lower, upper))))
      }
    }
    return result
  }
}

// MARK: - InklingPreparedAudioPrompt

struct InklingPreparedAudioPrompt {
  let tokens: MLXArray
  let buckets: MLXArray?
}

// MARK: - InklingAudioPromptProcessor

struct InklingAudioPromptProcessor: Sendable {
  let waveform: InklingWaveformProcessor
  let audioToken: Int
  let maximumPositions: Int

  nonisolated(nonsending) func prepare(
    tokens: [Int], audio: [UserInput.Audio]
  ) async throws -> InklingPreparedAudioPrompt {
    try validate(tokens: tokens, audioCount: audio.count)
    var samples: [MLXArray] = []
    for clip in audio { samples.append(try await waveform.waveform(clip)) }
    return try prepareSamples(tokens: tokens, audio: samples)
  }

  func prepareSamples(tokens: [Int], audio: [MLXArray]) throws -> InklingPreparedAudioPrompt {
    try validate(tokens: tokens, audioCount: audio.count)
    let counts = try audio.map { clip in
      guard clip.ndim == 1 || clip.ndim == matrixRank, clip.size > 0 else {
        throw VLMError.processing("Check the Inkling audio waveform shape.")
      }
      return try waveform.frameCount(samples: clip.dim(0))
    }
    var total = tokens.count - audio.count
    for count in counts {
      guard count <= maximumPositions - total else {
        throw VLMError.processing(
          "Expanded Inkling audio tokens exceed the context window.")
      }
      total += count
    }
    var expanded: [Int] = []
    expanded.reserveCapacity(total)
    var countsIterator = counts.makeIterator()
    for token in tokens {
      if token == audioToken, let count = countsIterator.next() {
        expanded.append(contentsOf: repeatElement(audioToken, count: count))
      } else {
        expanded.append(token)
      }
    }
    let features = try audio.map(waveform.buckets)
    return InklingPreparedAudioPrompt(
      tokens: MLXArray(expanded, [1, expanded.count]),
      buckets: features.isEmpty ? nil : concatenated(features))
  }

  private func validate(tokens: [Int], audioCount: Int) throws {
    guard !tokens.isEmpty, tokens.count <= maximumPositions,
      (0...Int(Int32.max)).contains(audioToken),
      tokens.allSatisfy((0...Int(Int32.max)).contains),
      tokens.count(where: { $0 == audioToken }) == audioCount
    else {
      throw VLMError.processing(
        "Provide one Inkling audio placeholder per clip within the context window.")
    }
  }
}
