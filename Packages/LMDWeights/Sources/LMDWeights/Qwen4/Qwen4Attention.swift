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
  let indexer: Qwen4Indexer
  let rope: RoPE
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

  private func project(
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

  public struct Projection {
    public let input: MLXArray
    public let queries: MLXArray
    public let keys: MLXArray
    public let values: MLXArray
    public var scale: Float { 1 / sqrt(Float(args.headDim)) }
    public let total: Int
    let args: Qwen4MoEConfiguration
    let scores: MLXArray?

    public var mask: MLXArray? {
      scores.map { scores in
        Qwen4Indexer.mask(
          scores: scores, total: total, budget: args.indexerBudget, ratio: args.indexerCompressRatio
        )
      }
    }

    public var canSelectRows: Bool { input.dim(1) == 1 && scores != nil }

    public func rows(total: Int) -> MLXArray? {
      guard canSelectRows, let scores else { return nil }
      return Qwen4Indexer.decodeRows(
        scores: scores, total: total, budget: args.indexerBudget, ratio: args.indexerCompressRatio)
    }

    public func decode(keys: MLXArray, values: MLXArray, rows: MLXArray) -> MLXArray {
      let indices = rows[.ellipsis, .newAxis]
      let sequenceAxis = 2
      return MLXFast.scaledDotProductAttention(
        queries: queries,
        keys: takeAlong(keys, indices, axis: sequenceAxis),
        values: takeAlong(values, indices, axis: sequenceAxis),
        scale: scale,
        mask: .none)
    }
  }

  public struct Context<Cache> {
    let cache: Cache?
    let rotary: Qwen4Rotary?
    let rows: [Cache]?

    public init(cache: Cache?, rotary: Qwen4Rotary?, rows: [Cache]?) {
      self.cache = cache
      self.rotary = rotary
      self.rows = rows
    }
  }

  public func attend<Cache>(
    _ input: MLXArray,
    context: Context<Cache>,
    offset: (Cache?) -> Int,
    update: (Cache?, MLXArray, MLXArray) -> (MLXArray, MLXArray),
    apply: (Cache?, Projection) -> MLXArray
  ) -> MLXArray {
    project(input) { queries, keys, values, projected in
      func evaluate(_ cache: Cache?, row: Range<Int>?, angles: Qwen4Rotary?) -> MLXArray {
        func slice(_ array: MLXArray) -> MLXArray {
          guard let row else { return array }
          return array[row]
        }
        let start = offset(cache)
        func rotate(_ array: MLXArray) -> MLXArray {
          angles?.apply(slice(array)) ?? rope(slice(array), offset: start)
        }
        let scores = indexer.scores(slice(projected), rotary: angles) { update(cache, $0, $1) }
        let projection = Projection(
          input: slice(input),
          queries: rotate(queries),
          keys: rotate(keys),
          values: slice(values),
          total: start + input.dim(1),
          args: args,
          scores: scores)
        return apply(cache, projection)
      }
      guard let rows = context.rows else {
        return evaluate(context.cache, row: nil, angles: context.rotary)
      }
      return concatenated(
        rows.enumerated().map { index, row in
          evaluate(row, row: index..<(index + 1), angles: nil)
        })
    }
  }
}
