//
//  RotaryDecoderLayer.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct RotaryAttentionLayout: Sendable {
  let hiddenSize: Int
  let heads: Int
  let keyValueHeads: Int
  let headDimension: Int
  var bias = false
  /// Qwen3 normalizes each query and key head.
  var headNormEpsilon: Float?
}

// MARK: - RotaryAttention

final class RotaryAttention: Module {
  private static let headAxis = 2
  private static let inverseSquareRoot: Float = -0.5

  @ModuleInfo(key: "q_proj") var query: Linear
  @ModuleInfo(key: "k_proj") var key: Linear
  @ModuleInfo(key: "v_proj") var value: Linear
  @ModuleInfo(key: "o_proj") var output: Linear
  @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm?
  @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm?
  private let layout: RotaryAttentionLayout

  init(_ layout: RotaryAttentionLayout) {
    self.layout = layout
    let queryWidth = layout.heads * layout.headDimension
    let keyValueWidth = layout.keyValueHeads * layout.headDimension
    _query.wrappedValue = Linear(layout.hiddenSize, queryWidth, bias: layout.bias)
    _key.wrappedValue = Linear(layout.hiddenSize, keyValueWidth, bias: layout.bias)
    _value.wrappedValue = Linear(layout.hiddenSize, keyValueWidth, bias: layout.bias)
    _output.wrappedValue = Linear(queryWidth, layout.hiddenSize, bias: false)
    if let epsilon = layout.headNormEpsilon {
      _queryNorm.wrappedValue = RMSNorm(dimensions: layout.headDimension, eps: epsilon)
      _keyNorm.wrappedValue = RMSNorm(dimensions: layout.headDimension, eps: epsilon)
    }
  }

  func callAsFunction(
    _ x: MLXArray,
    mask: MLXFast.ScaledDotProductAttentionMaskMode,
    cache: (any KVCache)?,
    rotate: (MLXArray) -> MLXArray
  ) -> MLXArray {
    let (batch, length) = (x.dim(0), x.dim(1))
    func split(_ rows: MLXArray, heads: Int, norm: RMSNorm? = nil) -> MLXArray {
      let shaped = rows.reshaped(batch, length, heads, -1)
      return (norm?(shaped) ?? shaped).swappedAxes(1, Self.headAxis)
    }
    let queries = split(query(x), heads: layout.heads, norm: queryNorm)
    let keys = split(key(x), heads: layout.keyValueHeads, norm: keyNorm)
    let values = split(value(x), heads: layout.keyValueHeads)
    let attended = attentionWithCacheUpdate(
      queries: rotate(queries),
      keys: rotate(keys),
      values: values,
      cache: cache,
      scale: pow(Float(layout.headDimension), Self.inverseSquareRoot),
      mask: mask)
    return output(attended.swappedAxes(1, Self.headAxis).reshaped(batch, length, -1))
  }
}

// MARK: - RotaryDecoderLayer

final class RotaryDecoderLayer: Module {
  @ModuleInfo(key: "self_attn") var attention: RotaryAttention
  @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
  let mlp: any UnaryLayer

  init(_ layout: RotaryAttentionLayout, epsilon: Float, mlp: any UnaryLayer) {
    _attention.wrappedValue = RotaryAttention(layout)
    _inputNorm.wrappedValue = RMSNorm(dimensions: layout.hiddenSize, eps: epsilon)
    _postNorm.wrappedValue = RMSNorm(dimensions: layout.hiddenSize, eps: epsilon)
    self.mlp = mlp
  }

  func callAsFunction(
    _ x: MLXArray,
    mask: MLXFast.ScaledDotProductAttentionMaskMode,
    cache: (any KVCache)?,
    rotate: (MLXArray) -> MLXArray
  ) -> MLXArray {
    let hidden = x + attention(inputNorm(x), mask: mask, cache: cache, rotate: rotate)
    return hidden + mlp(postNorm(hidden))
  }
}
