//
//  DeepseekV41Engram.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// NumPy SeedSequence and PCG64 select the same odd multipliers as the Flash tokenizer.
struct DeepseekV41Hash {
  struct Table {
    let primes: [Int]
    let factors: [Int]
  }

  let tokenMap: [Int]
  let tables: [Int: Table]
  let config: DeepseekV41Configuration.Text

  private static func seedWords(layer: Int) -> [UInt64] {
    let hashMultiplier: UInt32 = 0x931e_8875
    let layerStride = 10_007
    let leftMultiplier: UInt32 = 0xca01_f9dd
    let rightMultiplier: UInt32 = 0x4973_f715
    let wordStart: UInt32 = 0x8b51_f9dd
    let wordMultiplier: UInt32 = 0x58f3_8ded
    let shift = UInt16.bitWidth
    let wordCount = 8
    let wordPair = 2
    var constant: UInt32 = 0x43b0_d7e5
    func hash(_ input: UInt32) -> UInt32 {
      var x = input ^ constant
      constant &*= hashMultiplier
      x &*= constant
      return x ^ (x >> shift)
    }
    var pool = [hash(UInt32(layerStride * layer)), hash(0), hash(0), hash(0)]
    for source in pool.indices {
      for destination in pool.indices where source != destination {
        let left = leftMultiplier &* pool[destination]
        let right = rightMultiplier &* hash(pool[source])
        let x = left &- right
        pool[destination] = x ^ (x >> shift)
      }
    }
    constant = wordStart
    let words = (0..<wordCount).map { index -> UInt64 in
      var x = pool[index % pool.count] ^ constant
      constant &*= wordMultiplier
      x &*= constant
      return UInt64(x ^ (x >> shift))
    }
    return stride(from: 0, to: wordCount, by: wordPair).map { index in
      words[index] | (words[index + 1] << UInt32.bitWidth)
    }
  }

  static func factors(layer: Int, count: Int, vocabulary: Int) -> [Int] {
    let seed = seedWords(layer: layer)
    let highIndex = 2
    let lowIndex = 3
    let rotationShift = 58
    let stride = 2
    let lowMultiplier: UInt64 = 4_865_540_595_714_422_341
    let highMultiplier: UInt64 = 2_549_297_995_355_413_924
    let carryShift = UInt64.bitWidth - 1
    let increment = (seed[highIndex] << 1 | seed[lowIndex] >> carryShift, seed[lowIndex] << 1 | 1)
    var high = increment.0
    var low = increment.1
    func add(_ hi: UInt64, _ lo: UInt64) {
      let (next, carry) = low.addingReportingOverflow(lo)
      high = high &+ hi &+ (carry ? 1 : 0)
      low = next
    }
    func advance() {
      let product = low.multipliedFullWidth(by: lowMultiplier)
      high =
        product.high &+ high &* lowMultiplier &+ low
        &* highMultiplier
      low = product.low
      add(increment.0, increment.1)
    }
    add(seed[0], seed[1])
    advance()
    let bound = UInt64(Int.max / vocabulary / stride)
    return (0..<count).map { _ in
      while true {
        advance()
        let value = high ^ low
        let shift = high >> rotationShift
        let rotated = (value >> shift) | (value &<< (0 &- shift))
        let scaled = rotated.multipliedFullWidth(by: bound)
        if scaled.low >= (0 &- bound) % bound { return Int(scaled.high) * stride + 1 }
      }
    }
  }

  static func validate(_ settings: DeepseekV41Configuration.Text) throws {
    _ = try layout(settings)
  }

  private static func layout(_ settings: DeepseekV41Configuration.Text) throws -> [Int: Table] {
    guard settings.engramLayers.count == settings.engramRows.count else {
      throw ModelFactoryError.invalidConfiguration("Check the Engram table count.")
    }
    guard !settings.engramLayers.isEmpty else { return [:] }
    let smallestNgram = 2
    let largestNgram = 4
    let headLimit = 8
    let widthLimit = 256
    let vocabularyLimit = 16_000_000
    guard (smallestNgram...largestNgram).contains(settings.ngramSize),
      (1...headLimit).contains(settings.engramHeads),
      (1...widthLimit).contains(settings.engramDim),
      (smallestNgram...vocabularyLimit).contains(settings.engramVocab),
      (0..<settings.vocabulary).contains(settings.padID),
      (1...settings.vocabulary).contains(settings.compressedVocab)
    else { throw ModelFactoryError.invalidConfiguration("Invalid Engram dimensions.") }
    func prime(_ number: Int) -> Bool {
      var index = 2
      while index <= number / index {
        if number.isMultiple(of: index) { return false }
        index += 1
      }
      return true
    }
    var next = settings.engramVocab - 1
    var result: [Int: Table] = [:]
    for (layer, rows) in zip(settings.engramLayers, settings.engramRows) {
      let primes = (0..<(settings.ngramSize - 1) * settings.engramHeads).map { _ in
        repeat { next += 1 } while !prime(next)
        return next
      }
      guard primes.reduce(0, +) == rows else {
        throw ModelFactoryError.invalidConfiguration(
          "Incorrect Engram rows in layer \(layer).")
      }
      result[layer] = Table(
        primes: primes,
        factors: factors(
          layer: layer, count: settings.ngramSize, vocabulary: settings.compressedVocab))
    }
    return result
  }

  init(_ config: DeepseekV41Configuration.Text, tokenMap: [Int]) throws {
    guard tokenMap.count == config.vocabulary, tokenMap.min() == 0,
      tokenMap.max() == config.compressedVocab - 1
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check engram_token_map.json against the text vocabulary.")
    }
    self.tokenMap = tokenMap
    self.config = config
    tables = try Self.layout(config)
  }

  func lookup(_ ids: MLXArray, history: inout [[Int]]) -> [Int: MLXArray] {
    let batch = ids.dim(0)
    let length = ids.dim(1)
    let depth = config.ngramSize - 1
    let pad = tokenMap[config.padID]
    if history.isEmpty {
      history = Array(repeating: Array(repeating: pad, count: depth), count: batch)
    }
    let tokens = ids.asArray(Int.self)
    var indices = tables.mapValues { _ in [Int32]() }
    for row in 0..<batch {
      var recent = history[row]
      for position in 0..<length {
        recent.append(tokenMap[tokens[row * length + position]])
        for (layer, table) in tables {
          var hash = recent[depth] * table.factors[0]
          var offset = 0
          for shift in 1...depth {
            hash ^= recent[depth - shift] * table.factors[shift]
            for head in 0..<config.engramHeads {
              let prime = table.primes[(shift - 1) * config.engramHeads + head]
              indices[layer, default: []].append(Int32(offset + hash % prime))
              offset += prime
            }
          }
        }
        recent.removeFirst()
      }
      history[row] = recent
    }
    return indices.mapValues { MLXArray($0).reshaped(batch, length, -1) }
  }
}

// MARK: - DeepseekV41Engram

final class DeepseekV41Engram: Module {
  @ModuleInfo var embed: Embedding
  @ModuleInfo var wkv: Linear
  @ParameterInfo(key: "q_weight") var queryWeight: MLXArray
  @ParameterInfo(key: "k_weight") var keyWeight: MLXArray
  let config: DeepseekV41Configuration.Text

  init(_ settings: DeepseekV41Configuration.Text, table: Int) {
    config = settings
    _embed.wrappedValue = Embedding(
      embeddingCount: settings.engramRows[table], dimensions: settings.engramDim)
    _wkv.wrappedValue = Linear(
      (settings.ngramSize - 1) * settings.engramHeads * settings.engramDim,
      (settings.streams + 1) * settings.hiddenSize,
      bias: false)
    _queryWeight.wrappedValue = MLXArray.ones([settings.streams, settings.hiddenSize])
    _keyWeight.wrappedValue = MLXArray.ones([settings.streams, settings.hiddenSize])
    super.init()
  }

  func callAsFunction(_ features: MLXArray, ids: MLXArray) -> MLXArray {
    let width = config.hiddenSize
    let latent = wkv(embed(ids).reshaped(features.dim(0), features.dim(1), -1)).asType(.float32)
    let key = latent[.ellipsis, ..<(-width)].reshaped(features.shape)
    let streamAxis = 2
    let value = latent[.ellipsis, (-width)...].expandedDimensions(axis: streamAxis)
    let x = features.asType(.float32)
    let queryNorm = MLXFast.rmsNorm(x, weight: .mlxNone, eps: config.epsilon)
    let keyNorm = MLXFast.rmsNorm(key, weight: .mlxNone, eps: config.epsilon)
    let product = queryNorm * keyNorm * (queryWeight.asType(.float32) * keyWeight.asType(.float32))
    let score = product.sum(axis: -1, keepDims: true) / sqrt(Float(width))
    let scoreFloor: Float = 1e-6
    let magnitude = sqrt(maximum(abs(score), scoreFloor))
    let gate = sigmoid(MLX.where(score .< 0, -magnitude, magnitude))
    return (x + gate * value).asType(features.dtype)
  }
}
