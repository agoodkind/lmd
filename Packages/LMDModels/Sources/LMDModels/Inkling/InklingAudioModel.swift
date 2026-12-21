//
//  InklingAudioModel.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let defaultChunk = 256
private let defaultEpsilon: Float = 1e-6
private let frameMatrixRank = 2
private let melAxis = -2

struct InklingAudioConfiguration: Decodable, Sendable {
  let melBins: Int
  let bucketCount: Int
  let frameChunk: Int
  let epsilon: Float

  enum CodingKeys: String, CodingKey {
    case melBins = "n_mel_bins"
    case bucketCount = "mel_vocab_size"
    case frameChunk = "max_frames_per_chunk"
    case epsilon = "rms_norm_eps"
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    melBins = try values.decode(Int.self, forKey: .melBins)
    bucketCount = try values.decode(Int.self, forKey: .bucketCount)
    frameChunk = try values.decodeIfPresent(Int.self, forKey: .frameChunk) ?? defaultChunk
    epsilon = try values.decodeIfPresent(Float.self, forKey: .epsilon) ?? defaultEpsilon
  }
}

// MARK: - InklingAudioModel

/// First-generation Inkling sums one bucket embedding per mel channel to make
/// each audio frame a language embedding.
final class InklingAudioModel: Module {
  private let settings: InklingAudioConfiguration
  private let textWidth: Int
  @ModuleInfo(key: "embed_audio_tokens") private var embedding: Embedding
  @ModuleInfo(key: "norm") private var norm: RMSNorm

  init(_ settings: InklingAudioConfiguration, textWidth: Int) throws {
    guard settings.melBins > 0, settings.bucketCount > 0,
      settings.bucketCount <= Int(Int32.max) / settings.melBins,
      settings.frameChunk > 0, textWidth > 0, settings.epsilon.isFinite,
      settings.epsilon > 0
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Inkling discrete mel dimensions.")
    }
    let rows = settings.melBins * settings.bucketCount
    guard textWidth <= Int(Int32.max) / rows else {
      throw ModelFactoryError.invalidConfiguration(
        "The Inkling audio embedding exceeds the tensor limit.")
    }
    self.settings = settings
    self.textWidth = textWidth
    _embedding.wrappedValue = Embedding(embeddingCount: rows, dimensions: textWidth)
    _norm.wrappedValue = RMSNorm(dimensions: textWidth, eps: settings.epsilon)
    super.init()
  }

  /// Converts bucket IDs in [..., frames, mel channels] order to [..., frames, text width].
  func callAsFunction(_ bucketIDs: MLXArray) throws -> MLXArray {
    guard bucketIDs.ndim >= frameMatrixRank, bucketIDs.size > 0, bucketIDs.dtype.isInteger,
      bucketIDs.dim(-1) == settings.melBins
    else {
      throw VLMError.processing(
        "Provide integer Inkling audio buckets for every mel channel.")
    }
    let invalid = logicalOr(bucketIDs .< 0, bucketIDs .>= settings.bucketCount)
    guard !invalid.any().item(Bool.self) else {
      throw VLMError.processing(
        "An Inkling audio bucket falls outside the configured vocabulary.")
    }
    let shape = Array(bucketIDs.shape.dropLast()) + [textWidth]
    let frames = bucketIDs.asType(.int32).reshaped(-1, settings.melBins)
    let offsets = MLXArray.arange(settings.melBins, dtype: .int32) * Int32(settings.bucketCount)

    func embed(_ frames: MLXArray) -> MLXArray {
      norm(embedding(frames + offsets).sum(axis: melAxis))
    }

    let count = frames.dim(0)
    let chunk = settings.frameChunk
    guard count > chunk else { return embed(frames).reshaped(shape) }
    var outputs: [MLXArray] = []
    for first in stride(from: 0, to: count, by: chunk) {
      let end = first + min(chunk, count - first)
      let result = embed(frames[first..<end])
      eval(result)
      outputs.append(result)
    }
    return concatenated(outputs).reshaped(shape)
  }
}
