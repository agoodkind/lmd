//
//  Glm4VMoEAttentionGeometry.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Glm4VMoEAttentionGeometry: Sendable {
  let hiddenSize: Int
  let queryHeads: Int
  let keyValueHeads: Int
  let headDimension: Int
  let sections: [Int]
  let theta: Float

  var rotaryDimension: Int { headDimension / Glm4VLimits.halves }

  init(_ layout: Glm4VConfiguration) throws {
    hiddenSize = layout.text.hiddenSize
    queryHeads = layout.text.numAttentionHeads
    keyValueHeads = layout.text.numKeyValueHeads
    headDimension = layout.headDimension
    sections = layout.sections
    theta = layout.theta
    guard hiddenSize > 0, queryHeads > 0, keyValueHeads > 0,
      queryHeads.isMultiple(of: keyValueHeads), headDimension > 0,
      headDimension.isMultiple(of: Glm4VLimits.rotaryGroup), headDimension <= Int.max / queryHeads,
      theta.isFinite, theta > 0
    else {
      throw ModelFactoryError.invalidConfiguration("Check GLM-4V MoE attention geometry.")
    }
    let frequencies = headDimension / Glm4VLimits.rotaryGroup
    guard sections.count == Glm4VLimits.axes,
      sections.allSatisfy({ (1...frequencies).contains($0) }),
      sections.reduce(0, +) == frequencies
    else {
      throw ModelFactoryError.invalidConfiguration("Check GLM-4V MoE rotary sections.")
    }
  }
}

// MARK: - Glm4VMoELanguageAttention

final class Glm4VMoELanguageAttention: Module {
  let geometry: Glm4VMoEAttentionGeometry
  private let rotary: Glm4VMoEPositionRotary

  @ModuleInfo(key: "q_proj") var query: Linear
  @ModuleInfo(key: "k_proj") var key: Linear
  @ModuleInfo(key: "v_proj") var value: Linear
  @ModuleInfo(key: "o_proj") var output: Linear

  init(_ geometry: Glm4VMoEAttentionGeometry) {
    self.geometry = geometry
    let queryWidth = geometry.queryHeads * geometry.headDimension
    let keyValueWidth = geometry.keyValueHeads * geometry.headDimension
    _query.wrappedValue = Linear(geometry.hiddenSize, queryWidth, bias: true)
    _key.wrappedValue = Linear(geometry.hiddenSize, keyValueWidth, bias: true)
    _value.wrappedValue = Linear(geometry.hiddenSize, keyValueWidth, bias: true)
    _output.wrappedValue = Linear(queryWidth, geometry.hiddenSize, bias: false)
    rotary = Glm4VMoEPositionRotary(geometry)
  }

  func callAsFunction(
    _ input: MLXArray,
    positions: MLXArray,
    mask: MLXFast.ScaledDotProductAttentionMaskMode,
    cache: (any KVCache)?
  ) -> MLXArray {
    let (batch, length) = (input.dim(0), input.dim(1))
    let width = geometry.headDimension
    let queries = query(input).reshaped(batch, length, geometry.queryHeads, width)
      .swappedAxes(1, Glm4VLimits.headAxis)
    let keys = key(input).reshaped(batch, length, geometry.keyValueHeads, width)
      .swappedAxes(1, Glm4VLimits.headAxis)
    let values = value(input).reshaped(batch, length, geometry.keyValueHeads, width)
      .swappedAxes(1, Glm4VLimits.headAxis)
    let (cosine, sine) = rotary.embedding(positions, dtype: queries.dtype)
    let attended = attentionWithCacheUpdate(
      queries: rotary.apply(queries, cosine: cosine, sine: sine),
      keys: rotary.apply(keys, cosine: cosine, sine: sine),
      values: values,
      cache: cache,
      scale: 1 / sqrt(Float(width)),
      mask: mask)
    return output(attended.swappedAxes(1, Glm4VLimits.headAxis).reshaped(batch, length, -1))
  }
}

// MARK: - Glm4VMoEPositionRotary

private struct Glm4VMoEPositionRotary {
  let width: Int
  let inverseFrequencies: MLXArray
  let sectionCuts: [Int]

  init(_ geometry: Glm4VMoEAttentionGeometry) {
    width = geometry.rotaryDimension
    let powers =
      MLXArray(stride(from: 0, to: width, by: Glm4VLimits.halves)).asType(.float32) / Float(width)
    inverseFrequencies = 1 / pow(geometry.theta, powers)
    sectionCuts = [geometry.sections[0], geometry.sections[0] + geometry.sections[1]]
  }

  func embedding(_ positions: MLXArray, dtype: DType) -> (MLXArray, MLXArray) {
    let frequencies = positions.asType(.float32)[.ellipsis, .newAxis] * inverseFrequencies
    let axes = split(frequencies, indices: sectionCuts, axis: -1)
    let selected = concatenated(
      [axes[0][0], axes[1][1], axes[Glm4VLimits.widthIndex][Glm4VLimits.widthIndex]], axis: -1)
    let angles = concatenated([selected, selected], axis: -1).expandedDimensions(axis: 1)
    return (cos(angles).asType(dtype), sin(angles).asType(dtype))
  }

  func apply(_ input: MLXArray, cosine: MLXArray, sine: MLXArray) -> MLXArray {
    let half = width / Glm4VLimits.halves
    let first = input[.ellipsis, ..<half]
    let second = input[.ellipsis, half..<width]
    let prefix = input[.ellipsis, ..<width]
    let rotated = concatenated([-second, first], axis: -1)
    return concatenated(
      [prefix * cosine + rotated * sine, input[.ellipsis, width...]], axis: -1)
  }
}

// MARK: - Glm4VMoELanguageDecoderLayer

final class Glm4VMoELanguageDecoderLayer: Module {
  @ModuleInfo(key: "self_attn") var attention: Glm4VMoELanguageAttention
  @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var attentionNorm: RMSNorm
  let mlp: UnaryLayer

  init(
    geometry: Glm4VMoEAttentionGeometry,
    normEps: Float,
    feedForward: Glm4VMoEFeedForwardConfiguration,
    layerIndex: Int
  ) throws {
    guard geometry.hiddenSize == feedForward.hiddenSize else {
      throw ModelFactoryError.invalidConfiguration("Check the GLM-4V MoE decoder width.")
    }
    mlp = try feedForward.makeLayer(at: layerIndex)
    _attention.wrappedValue = Glm4VMoELanguageAttention(geometry)
    _inputNorm.wrappedValue = RMSNorm(dimensions: geometry.hiddenSize, eps: normEps)
    _attentionNorm.wrappedValue = RMSNorm(dimensions: geometry.hiddenSize, eps: normEps)
  }

  func callAsFunction(
    _ input: MLXArray,
    positions: MLXArray,
    mask: MLXFast.ScaledDotProductAttentionMaskMode,
    cache: (any KVCache)?
  ) -> MLXArray {
    let hidden =
      input + attention(inputNorm(input), positions: positions, mask: mask, cache: cache)
    return hidden + mlp(attentionNorm(hidden))
  }
}
