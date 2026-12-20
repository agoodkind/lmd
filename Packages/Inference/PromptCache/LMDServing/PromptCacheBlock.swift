//
//  PromptCacheBlock.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX

/// Each block owns its tensor memory. A view would retain the full prompt after eviction.
public final class PromptCacheBlock {
  public static let size = 128
  let layers: [[MLXArray]]

  init(_ layers: [[MLXArray]], range: Range<Int>) {
    self.layers = layers.map { arrays in
      arrays.map { tensor in
        let slice = tensor[0..., 0..., range]
        return withExtendedLifetime(slice) {
          MLXArray(data: slice.asData(access: .noCopyIfContiguous))
        }
      }
    }
  }

  public var bytes: Int { layers.joined().reduce(0) { $0 + $1.nbytes } }

  // Equal token IDs can produce different attention bytes after recomputation or quantization.
  func matches(_ states: [[MLXArray]], range: Range<Int>) -> Bool {
    guard layers.count == states.count else { return false }
    for (layer, state) in zip(layers, states) {
      guard layer.count == state.count else { return false }
      for (old, tensor) in zip(layer, state) {
        let new = tensor[0..., 0..., range]
        guard old.dtype == new.dtype, old.shape == new.shape else { return false }
        let equal = withExtendedLifetime((old, new)) {
          old.asData(access: .noCopyIfContiguous).data
            == new.asData(access: .noCopyIfContiguous).data
        }
        guard equal else { return false }
      }
    }
    return true
  }
}
