//
//  GlmVisionEncoder.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

public protocol GlmVisionEncoder: Module {
  var patchDType: DType { get }

  func callAsFunction(_ hiddenStates: MLXArray, frames: [THW]) -> MLXArray
  func sanitize(weights: [String: MLXArray]) -> [String: MLXArray]
}

// MARK: - GlmTextDecoder

public protocol GlmTextDecoder: Module {
  var embedTokens: Embedding { get }
  var adapterLayers: [Module] { get }

  func callAsFunction(
    _ inputs: MLXArray?, cache: [KVCache]?, inputEmbedding: MLXArray?, positionIds: MLXArray?
  ) -> MLXArray
}

// MARK: - GlmImagePositions

public protocol GlmImagePositions: Module {
  func callAsFunction(_ coordinates: MLXArray, frame: THW) -> MLXArray
}

// MARK: - GlmImagePositions

extension GlmImagePositions {
  func callAsFunction(_ coordinates: MLXArray, frames: [THW]) -> MLXArray {
    var start = 0
    let positions = frames.map { frame in
      let end = start + frame.product
      let positioned = self(coordinates[start..<end], frame: frame)
      start = end
      return positioned
    }
    return concatenated(positions)
  }
}

func glmVisionProduct(_ gate: MLXArray, _ up: MLXArray, limit: Float?) -> MLXArray {
  guard let limit else { return swiGLU(gate, up) }
  return swiGLU(minimum(gate, limit), clip(up, min: -limit, max: limit))
}
