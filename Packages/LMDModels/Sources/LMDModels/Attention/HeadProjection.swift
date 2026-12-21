//
//  HeadProjection.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXNN

/// Each head has its own matrix. Kimi also uses the reverse projection for cached keys.
protocol HeadProjecting {
  func callAsFunction(_ input: MLXArray, transpose: Bool) -> MLXArray
}

// MARK: - HeadProjection

final class HeadProjection: Module, Quantizable, HeadProjecting {
  @ParameterInfo(key: "weight") private(set) var weight: MLXArray

  init(inputDims: Int, outputDims: Int, numHeads: Int) {
    let scale = sqrt(1 / Float(inputDims))
    _weight.wrappedValue = MLXRandom.uniform(
      low: -scale,
      high: scale,
      [numHeads, outputDims, inputDims])
    super.init()
  }

  func callAsFunction(_ input: MLXArray, transpose: Bool = true) -> MLXArray {
    let rowAxis = -2
    return input.matmul(transpose ? weight.swappedAxes(-1, rowAxis) : weight)
  }

  func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode) -> Module {
    QuantizedHeadProjection(weight: weight, groupSize: groupSize, bits: bits, mode: mode)
  }
}

// MARK: - QuantizedHeadProjection

final class QuantizedHeadProjection: Module, Quantized, HeadProjecting {
  let groupSize: Int
  let bits: Int
  let mode: QuantizationMode

  @ParameterInfo(key: "weight") private(set) var weight: MLXArray
  @ParameterInfo(key: "scales") private(set) var scales: MLXArray
  @ParameterInfo(key: "biases") private(set) var biases: MLXArray?

  init(weight: MLXArray, groupSize: Int, bits: Int, mode: QuantizationMode) {
    self.groupSize = groupSize
    self.bits = bits
    self.mode = mode
    let packed = MLX.quantized(weight, groupSize: groupSize, bits: bits, mode: mode)
    _weight.wrappedValue = packed.0
    _scales.wrappedValue = packed.1
    _biases.wrappedValue = packed.2
    super.init()
    freeze()
  }

  func callAsFunction(_ input: MLXArray, transpose: Bool = true) -> MLXArray {
    quantizedMM(
      input,
      weight,
      scales: scales,
      biases: biases,
      transpose: transpose,
      groupSize: groupSize,
      bits: bits,
      mode: mode)
  }
}
