//
//  QwenLayerCapture.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX

enum QwenLayerCapture {
  // The compiled decoder returns only the last layer. Drafts need the requested intermediate rows.
  static func collect(
    _ layerIDs: Set<Int>,
    forward: (@escaping (Int, MLXArray) -> Void) -> MLXArray
  ) -> (MLXArray, [Int: MLXArray]) {
    var captured = [Int: MLXArray]()
    let output = forward { index, hidden in
      if layerIDs.contains(index) { captured[index] = hidden }
    }
    return (output, captured)
  }
}
