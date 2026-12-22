//
//  Qwen3OmniAudioPlacement.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXVLM

/// Qwen3 Omni replaces the audio markers in clip and frame order before decoding text.
enum Qwen3OmniAudioPlacement {
  static func insert(
    _ audio: [MLXArray?],
    into embeddings: MLXArray,
    inputIDs: MLXArray,
    audioTokenID: Int
  ) throws -> MLXArray {
    let tokenRank = 2
    let embeddingRank = 3
    guard inputIDs.ndim == tokenRank, inputIDs.dtype.isInteger, embeddings.ndim == embeddingRank,
      embeddings.dtype.isFloatingPoint, audioTokenID >= 0,
      Array(embeddings.shape.prefix(tokenRank)) == inputIDs.shape, audio.count == inputIDs.dim(0),
      embeddings.dim(0) > 0, embeddings.dim(1) > 0, embeddings.dim(-1) > 0
    else {
      throw VLMError.processing("Match Qwen3 Omni audio inputs to the prepared prompts.")
    }

    let width = embeddings.dim(-1)
    let rowLength = inputIDs.dim(1)
    let tokens = inputIDs.asArray(Int.self)
    var positions = [Int]()
    var features = [MLXArray]()
    for (row, projected) in audio.enumerated() {
      try Task.checkCancellation()
      let start = row * rowLength
      let range = start..<(start + rowLength)
      let indices = range.filter { tokens[$0] == audioTokenID }
      if let projected {
        guard !indices.isEmpty, projected.shape == [indices.count, width],
          projected.dtype.isFloatingPoint
        else {
          throw VLMError.processing("Match Qwen3 Omni audio features to each prompt's markers.")
        }
        positions.append(contentsOf: indices)
        features.append(projected.asType(embeddings.dtype))
      } else if !indices.isEmpty {
        throw VLMError.processing("Provide audio features for each Qwen3 Omni audio marker.")
      }
    }
    guard !positions.isEmpty else { return embeddings }
    let result = embeddings.reshaped(-1, width)
    result[MLXArray(positions), 0...] = concatenated(features)
    return result.reshaped(embeddings.shape)
  }
}
