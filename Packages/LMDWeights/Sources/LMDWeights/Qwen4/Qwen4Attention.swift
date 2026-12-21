//
//  Qwen4Attention.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXNN

public final class Qwen4Attention: Module {
  public let args: Qwen4MoEConfiguration
  public let indexer: Qwen4Indexer
  public let rope: RoPE
  @ModuleInfo(key: "q_proj") var query: Linear
  @ModuleInfo(key: "k_proj") var key: Linear
  @ModuleInfo(key: "v_proj") var value: Linear
  @ModuleInfo(key: "o_proj") var output: Linear
  @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
  @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm

  public init(_ config: Qwen4MoEConfiguration) {
    args = config
    let dim = config.headDim
    let size = config.hiddenSize
    indexer = Qwen4Indexer(config)
    rope = RoPE(dimensions: config.rotaryDim, base: config.ropeParameters.ropeTheta)
    _query.wrappedValue = Linear(
      size, Self.queryParts * config.numAttentionHeads * dim, bias: false)
    _key.wrappedValue = Linear(size, config.numKeyValueHeads * dim, bias: false)
    _value.wrappedValue = Linear(size, config.numKeyValueHeads * dim, bias: false)
    _output.wrappedValue = Linear(config.numAttentionHeads * dim, size, bias: false)
    _queryNorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
    _keyNorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
  }

  private static let queryParts = 2

  public func project(
    _ x: MLXArray,
    attend: (MLXArray, MLXArray, MLXArray, MLXArray) -> MLXArray
  ) -> MLXArray {
    let (batch, length, _) = x.shape3
    let headAxis = 2
    let parts = query(x).reshaped(batch, length, args.numAttentionHeads, -1).split(
      parts: Self.queryParts, axis: -1)
    let queries = queryNorm(parts[0]).swappedAxes(1, headAxis)
    let keys = keyNorm(key(x).reshaped(batch, length, args.numKeyValueHeads, -1)).swappedAxes(
      1, headAxis)
    let values = value(x).reshaped(batch, length, args.numKeyValueHeads, -1).swappedAxes(
      1, headAxis)
    let attended = attend(queries, keys, values, indexer.projection(x))
    let merged = attended.swappedAxes(1, headAxis).reshaped(batch, length, -1)
    return output(merged * sigmoid(parts[1].reshaped(batch, length, -1)))
  }
}
