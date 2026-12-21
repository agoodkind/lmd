//
//  InklingPackedExperts.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

/// ModelOpt packs two E2M1 values per byte and keeps one E4M3 scale per 16 inputs.
private final class InklingNVFP4Projection: Module {
  @ParameterInfo var weight: MLXArray
  @ParameterInfo var scales: MLXArray

  init(experts: Int, input: Int, output: Int) {
    _weight.wrappedValue = MLXArray.zeros([experts, output, input / valuesPerWord], dtype: .uint32)
    _scales.wrappedValue = MLXArray.zeros([experts, output, input / groupSize], dtype: .uint8)
    super.init()
    freeze()
  }

  func callAsFunction(_ input: MLXArray, indices: MLXArray, sorted: Bool) -> MLXArray {
    gatherQuantizedMM(
      input,
      weight,
      scales: scales,
      rhsIndices: indices,
      transpose: true,
      groupSize: groupSize,
      bits: bits,
      mode: .nvfp4,
      sortedIndices: sorted)
  }
}

private let valuesPerWord = 8
private let groupSize = 16
private let bits = 4
private let rowAxis = -2
private let expertAxis = -3
private let sortingThreshold = 64

// MARK: - InklingPackedExperts

/// The fused gate and up rows share an expert-level scale. The gate uses that
/// scale before SiLU. The expert output uses the up scale and the down scale.

final class InklingPackedExperts: Module {
  @ModuleInfo(key: "gate_proj") private var gate: InklingNVFP4Projection
  @ModuleInfo(key: "up_proj") private var up: InklingNVFP4Projection
  @ModuleInfo(key: "down_proj") private var down: InklingNVFP4Projection
  @ParameterInfo(key: "gate_scale") private var gateScale: MLXArray
  @ParameterInfo(key: "out_scale") private var outputScale: MLXArray

  init(_ shape: InklingSparseGeometry) {
    _gate.wrappedValue = InklingNVFP4Projection(
      experts: shape.routed, input: shape.hidden, output: shape.intermediate)
    _up.wrappedValue = InklingNVFP4Projection(
      experts: shape.routed, input: shape.hidden, output: shape.intermediate)
    _down.wrappedValue = InklingNVFP4Projection(
      experts: shape.routed, input: shape.intermediate, output: shape.hidden)
    _gateScale.wrappedValue = MLXArray.ones([shape.routed])
    _outputScale.wrappedValue = MLXArray.ones([shape.routed])
    super.init()
    freeze()
  }

  func callAsFunction(_ rows: MLXArray, _ indices: MLXArray) -> MLXArray {
    var input = expandedDimensions(rows, axes: [rowAxis, expertAxis])
    var selected = indices
    var inverse: MLXArray?
    let sorted = indices.size >= sortingThreshold
    if sorted {
      (input, selected, inverse) = gatherSort(x: input, indices: indices)
    }
    let shape = selected.shape + [1, 1]
    let gateRows = gate(input, indices: selected, sorted: sorted)
    let scaledGate = gateRows * gateScale[selected].asType(gateRows.dtype).reshaped(shape)
    let upRows = up(input, indices: selected, sorted: sorted)
    let output = down(
      silu(scaledGate) * upRows, indices: selected, sorted: sorted)
    let scaled = output * outputScale[selected].asType(output.dtype).reshaped(shape)
    if let inverse {
      return scatterUnsort(x: scaled, invOrder: inverse, shape: indices.shape)
        .squeezed(axis: rowAxis)
    }
    return scaled.squeezed(axis: rowAxis)
  }
}
