//
//  NativeMTPPromptState.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX

public struct NativeMTPPromptState {
  public static let scopePrefix = "native-mtp-v1:"
  public static let maximumPrefix = 64

  public let assistant: [MLXArray]
  public let boundaryHidden: MLXArray

  public init(assistant: [MLXArray], boundaryHidden: MLXArray) {
    self.assistant = assistant
    self.boundaryHidden = boundaryHidden
  }

  public static func plainAttention(_ state: [MLXArray], heads: Int, length: Int, width: Int)
    -> Bool
  {
    let shape = [1, heads, length, width]
    let tensorCount = 2
    return state.count == tensorCount && state[0].dtype == state[1].dtype
      && state.allSatisfy { tensor in
        tensor.shape == shape && [.float16, .bfloat16, .float32].contains(tensor.dtype)
      }
  }
}
