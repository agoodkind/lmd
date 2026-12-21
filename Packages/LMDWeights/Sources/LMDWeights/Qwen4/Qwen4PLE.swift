//
//  Qwen4PLE.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXNN

// Preserve the history of each sequence when the batch includes right padding.
func qwen4History(_ input: MLXArray, count: Int, lengths: MLXArray?) -> MLXArray {
  let start = input.dim(1) - count
  guard let lengths else {
    return MLX.contiguous(input[0..., start...])
  }
  let valid = clip(lengths, min: 0, max: start)
  var positions = valid[0..., .newAxis] + MLXArray(0..<count)
  let vectorRank = 3
  if input.ndim == vectorRank { positions = positions[.ellipsis, .newAxis] }
  return takeAlong(input, positions, axis: 1)
}

// MARK: - Qwen4NGram

public final class Qwen4NGram: Module {
  public let sizes: [Int]
  public let multipliers: [Int64]
  let heads: Int
  let eos: Int
  @ModuleInfo(key: "ngram_embedding") var tables: [Embedding]

  init(_ config: Qwen4MoEConfiguration, index: Int) {
    let defaultSeed: UInt64 = 1_234
    let layerStride = 10_007
    let factor: UInt64 = 2
    eos = config.eosTokenId
    heads = config.headsPerNgram
    let count = heads * (config.ngramSize - 1)
    let dim = config.pleEmbedDim / count
    var candidate = config.ngramVocabSizeBase
    var primes = [Int]()
    while primes.count < (index + 1) * count {
      if Self.isPrime(candidate) { primes.append(candidate) }
      candidate += 1
    }
    sizes = Array(primes.suffix(count))
    let seed = (config.seed ?? defaultSeed) &+ UInt64(layerStride * index)
    let bound = UInt64(Int64.max) / UInt64(config.vocabSize) / factor
    multipliers = (0..<config.ngramSize).map { position in
      let random = Self.splitMix(seed, position: position)
      return Int64(factor * (random % bound) + 1)
    }
    _tables.wrappedValue = sizes.map { Embedding(embeddingCount: $0, dimensions: dim) }
  }

  private static func isPrime(_ value: Int) -> Bool {
    var divisor = 2
    while divisor <= value / divisor {
      if value.isMultiple(of: divisor) { return false }
      divisor += 1
    }
    return true
  }

  private static func splitMix(_ seed: UInt64, position: Int) -> UInt64 {
    let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    let sequenceOffset = 2
    let highShift = 30
    let lowShift = 27
    let finalShift = 31
    let high: UInt64 = 0xBF58_476D_1CE4_E5B9
    let low: UInt64 = 0x94D0_49BB_1331_11EB
    var mixedSeed = seed &+ (gamma &* UInt64(position + sequenceOffset))
    mixedSeed = (mixedSeed ^ (mixedSeed >> highShift)) &* high
    mixedSeed = (mixedSeed ^ (mixedSeed >> lowShift)) &* low
    return mixedSeed ^ (mixedSeed >> finalShift)
  }

  func callAsFunction(_ ids: MLXArray, previousTokens: MLXArray?, lengths: MLXArray?) -> (
    MLXArray, MLXArray
  ) {
    let depth = multipliers.count - 1
    let previous =
      previousTokens
      ?? MLXArray.full([ids.dim(0), depth], values: MLXArray(eos), dtype: ids.dtype)
    let history = concatenated([previous, ids], axis: 1)
    let next = qwen4History(history, count: depth, lengths: lengths)
    let factors = MLXArray(multipliers)
    var mixed = ids.asType(.int64) * factors[0]
    var indices = [MLXArray]()
    var prior: MLXArray?
    for shift in 1...depth {
      let start = depth - shift
      var token = history[0..., start..<(start + ids.dim(1))]
      // Do not hash older tokens across the previous end-of-sequence marker.
      if let prior { token = MLX.where(prior .== eos, eos, token) }
      prior = token
      mixed = bitwiseXOr(mixed, token.asType(.int64) * factors[shift])
      let begin = (shift - 1) * heads
      let moduli = MLXArray(sizes[begin..<(begin + heads)].map(Int64.init))
      let rows = remainder(mixed[.ellipsis, .newAxis], moduli).asType(.int32)
      for head in 0..<heads {
        indices.append(rows[.ellipsis, head])
      }
    }
    let vectors = concatenated(tables.indices.map { tables[$0](indices[$0]) }, axis: -1)
    return (vectors, next)
  }
}

// MARK: - Qwen4PLE

public final class Qwen4PLE: Module {
  let args: Qwen4MoEConfiguration
  let conv1d: Conv1d
  @ModuleInfo(key: "ple_embedding") public private(set) var embedding: Qwen4NGram
  @ModuleInfo(key: "key_proj") var key: Linear
  @ModuleInfo(key: "value_proj") var value: Linear
  @ModuleInfo(key: "norm_key") var keyNorm: Qwen4GroupNorm
  @ModuleInfo(key: "norm_query") var queryNorm: Qwen4GroupNorm
  @ModuleInfo(key: "norm_conv") var convNorm: Qwen4GroupNorm

  public init(_ config: Qwen4MoEConfiguration, index: Int) {
    args = config
    _embedding.wrappedValue = Qwen4NGram(config, index: index)
    _key.wrappedValue = Linear(config.pleEmbedDim, config.width, bias: false)
    _value.wrappedValue = Linear(config.pleEmbedDim, config.hiddenSize, bias: false)
    _keyNorm.wrappedValue = Qwen4GroupNorm(config)
    _queryNorm.wrappedValue = Qwen4GroupNorm(config)
    _convNorm.wrappedValue = Qwen4GroupNorm(config)
    conv1d = Conv1d(
      inputChannels: config.width,
      outputChannels: config.width,
      kernelSize: config.pleConvKernelSize,
      dilation: config.ngramSize,
      groups: config.width,
      bias: false)
  }

  public struct Step {
    public let output: MLXArray
    public let tokens: MLXArray
    public let features: MLXArray
  }

  public func callAsFunction(
    _ x: MLXArray,
    ids: MLXArray,
    mask: MLXArray?,
    previous: (tokens: MLXArray?, features: MLXArray?),
    lengths: MLXArray?
  ) -> Step {
    let tokens = mask.map { MLX.where($0, ids, args.eosTokenId) } ?? ids
    let (vectors, nextTokens) = embedding(tokens, previousTokens: previous.tokens, lengths: lengths)
    let products = keyNorm(key(vectors)) * queryNorm(x)
    let groups = products.reshaped(x.dim(0), x.dim(1), args.hcCount, args.hiddenSize)
    let score = groups.sum(axis: -1, keepDims: true) / sqrt(Float(args.hiddenSize))
    let epsilon: Float = 1e-6
    let gate = sigmoid(sign(score) * sqrt(maximum(abs(score), epsilon)))
    let groupAxis = -2
    var result = (gate * value(vectors).expandedDimensions(axis: groupAxis)).reshaped(x.shape)
    if let mask { result = MLX.where(mask[.ellipsis, .newAxis], result, 0) }
    let keep = args.ngramSize * (args.pleConvKernelSize - 1)
    let past = previous.features ?? MLXArray.zeros([x.dim(0), keep, args.width], dtype: x.dtype)
    let full = concatenated([past, convNorm(result)], axis: 1)
    let nextFeatures = qwen4History(full, count: keep, lengths: lengths)
    return Step(output: result + silu(conv1d(full)), tokens: nextTokens, features: nextFeatures)
  }
}
