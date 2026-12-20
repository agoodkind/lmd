//
//  AudioProcessor.swift
//  MLXInferenceCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX

private let log = AppLogger.logger(category: "AudioProcessor")

public struct AudioProcessor: Sendable {
  private static let rate = 16_000
  private static let duration = 30
  private static let maximumBands = 200
  private let bands: Int

  public init(nMels: Int = 80) {
    self.bands = nMels
    log.debug("audio_processor.created bands=\(nMels, privacy: .public)")
  }

  public enum AudioError: Error {
    case invalidMelCount
    case expectedMono16kHz
  }

  public func chunkAndProcess(samples: [Float], sampleRate: Float) throws -> [MLXArray] {
    guard sampleRate == Float(Self.rate) else { throw AudioError.expectedMono16kHz }
    let length = Self.duration * Self.rate
    return try stride(from: 0, to: samples.count, by: length).map { offset in
      let end = min(offset + length, samples.count)
      var chunk = Array(samples[offset..<end])
      chunk.append(contentsOf: repeatElement(0, count: length - chunk.count))
      return try generateMelSpectrogram(samples: chunk, sampleRate: sampleRate)
    }
  }

  public func generateMelSpectrogram(samples: [Float], sampleRate: Float) throws -> MLXArray {
    guard sampleRate == Float(Self.rate) else { throw AudioError.expectedMono16kHz }
    return try melSpectrogram(MLXArray(samples))
  }

  public func melSpectrogram(_ samples: MLXArray) throws -> MLXArray {
    guard samples.ndim == 1 else { throw AudioError.expectedMono16kHz }
    guard (1...Self.maximumBands).contains(bands) else { throw AudioError.invalidMelCount }
    let length = 400
    let hop = 160
    let count = samples.size / hop
    guard count > 0 else { return MLXArray.zeros([bands, 0]) }
    let halves = 2
    let halfWidth = length / halves
    let bins = halfWidth + 1
    let paddedSamples = padded(samples, widths: [IntOrPair(halfWidth)])
    let frames = asStrided(paddedSamples, [count, length], strides: [hop, 1])
    let half = 0.5
    let window = MLXArray(
      (0..<length).map { index in
        Float(half - half * cos(Double(halves) * Double.pi * Double(index) / Double(length)))
      })
    let magnitudes = abs(MLXFFT.rfft(frames * window))
    let melScale = 2_595.0
    let corner = 700.0
    let nyquist = Double(Self.rate) / Double(halves)
    let base = 10.0
    let maxMel = melScale * log10(1.0 + nyquist / corner)
    let endpoints = 2
    let edges = (0..<(bands + endpoints)).map { index in
      corner * (pow(base, maxMel * Double(index) / (melScale * Double(bands + 1))) - 1.0)
    }
    var weights = [Float](repeating: 0, count: bins * bands)
    for bin in 0..<bins {
      let frequency = Double(bin * Self.rate) / Double(length)
      for band in 0..<bands {
        let rising = (frequency - edges[band]) / (edges[band + 1] - edges[band])
        let falling =
          (edges[band + endpoints] - frequency) / (edges[band + endpoints] - edges[band + 1])
        weights[bin * bands + band] = Float(max(0, min(rising, falling)))
      }
    }
    let energies = matmul(magnitudes * magnitudes, MLXArray(weights, [bins, bands]))
    let floor: Float = 1e-10
    return MLX.log10(maximum(energies, MLXArray(floor))).transposed()
  }
}
