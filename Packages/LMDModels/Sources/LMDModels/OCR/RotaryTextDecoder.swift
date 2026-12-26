//
//  RotaryTextDecoder.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

/// Decode prepared embeddings for the OCR models.
final class RotaryTextDecoder: Module {
  @ModuleInfo(key: "embed_tokens") var embedding: Embedding
  let layers: [RotaryDecoderLayer]
  let norm: RMSNorm
  private let rope: RoPE

  init(
    _ layout: RotaryAttentionLayout,
    vocabulary: Int,
    epsilon: Float,
    rope: RoPE,
    mlps: [any UnaryLayer]
  ) {
    _embedding.wrappedValue = Embedding(
      embeddingCount: vocabulary, dimensions: layout.hiddenSize)
    layers = mlps.map { RotaryDecoderLayer(layout, epsilon: epsilon, mlp: $0) }
    norm = RMSNorm(dimensions: layout.hiddenSize, eps: epsilon)
    self.rope = rope
  }

  func callAsFunction(_ embeddings: MLXArray, cache: [KVCache]?) -> MLXArray {
    let mask = createAttentionMask(h: embeddings, cache: cache?.first)
    var hidden = embeddings
    for (index, layer) in layers.enumerated() {
      // The cache advances before attention returns. Read its position first.
      let offset = cache?[index].ropeOffset
      hidden = layer(hidden, mask: mask, cache: cache?[index]) { [rope] rows in
        applyRotaryPosition(rope, to: rows, offset: offset)
      }
    }
    return norm(hidden)
  }
}
