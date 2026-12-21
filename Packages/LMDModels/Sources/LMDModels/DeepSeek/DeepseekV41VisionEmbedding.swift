//
//  DeepseekV41VisionEmbedding.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//
//  SPDX-License-Identifier: MIT
//

import Foundation
import MLX
import MLXNN
import MLXVLM

private enum VisionLayout {
  static let channels = 3
  static let attentionProjections = 3
  static let coordinateAxes = 2
  static let pair = 2
  static let normalizationEpsilon: Float = 1e-6
}

// MARK: - DeepseekV41VisionGeometry

struct DeepseekV41VisionGeometry: Sendable {
  let width: Int
  let heads: Int
  let depth: Int
  let intermediate: Int
  let patchSize: Int
  let theta: Float
  let merge: Int
  let languageWidth: Int
  let patchWidth: Int
  let mergeWidth: Int

  init(_ image: DeepseekV41VisionCheckpoint.Vision, languageWidth: Int) throws {
    let maximumWidth = 65_536
    let maximumLayers = 1_024
    let rotaryBlock = 4
    let maximumPatch = 256
    let maximumMerge = 16
    let defaultTheta: Float = 10_000
    width = image.width
    heads = image.heads
    depth = image.depth
    intermediate = image.intermediate
    patchSize = image.patch
    theta = image.theta ?? defaultTheta
    merge = image.merge
    guard (1...maximumWidth).contains(width), (1...maximumWidth).contains(intermediate),
      (1...maximumWidth).contains(languageWidth), (1...maximumLayers).contains(depth),
      heads > 0, width.isMultiple(of: heads), (width / heads).isMultiple(of: rotaryBlock),
      (1...maximumPatch).contains(patchSize), theta > 0, theta.isFinite,
      (1...maximumMerge).contains(merge)
    else {
      throw VLMError.processing("Check the DeepSeek V4.1 vision dimensions.")
    }
    self.languageWidth = languageWidth
    patchWidth = VisionLayout.channels * patchSize * patchSize
    mergeWidth = width * merge * merge
  }
}

// MARK: - DeepseekV41VisionEmbedding

final class DeepseekV41VisionEmbedding: Module {
  let vision: DeepseekV41VisionTower
  let aligner: DeepseekV41Aligner
  @ParameterInfo(key: "image_start") var imageStart: MLXArray
  @ParameterInfo(key: "image_newline") var imageNewline: MLXArray
  @ParameterInfo(key: "image_end") var imageEnd: MLXArray

  private let configuration: DeepseekV41VisionGeometry

  init(_ configuration: DeepseekV41VisionGeometry) {
    self.configuration = configuration
    vision = DeepseekV41VisionTower(configuration)
    aligner = DeepseekV41Aligner(configuration)
    _imageStart.wrappedValue = .zeros([configuration.languageWidth])
    _imageNewline.wrappedValue = .zeros([configuration.languageWidth])
    _imageEnd.wrappedValue = .zeros([configuration.languageWidth])
  }

  /// Patches use row-major grid order and channel-first pixels within each patch.
  func callAsFunction(_ patches: MLXArray, rows: Int, columns: Int) throws -> MLXArray {
    let (patchCount, overflow) = rows.multipliedReportingOverflow(by: columns)
    let size = configuration.patchSize
    guard rows > 0, columns > 0, !overflow,
      patches.shape == [patchCount, VisionLayout.channels, size, size]
    else { throw VLMError.processing("Provide the full DeepSeek V4.1 image patch grid.") }
    let features = vision(patches, rows: rows, columns: columns)
    let projected = aligner(features, rows: rows, columns: columns)
    let outputRows = (rows - 1) / configuration.merge + 1
    let outputColumns = (columns - 1) / configuration.merge + 1
    let projectedRows = projected.reshaped(outputRows, outputColumns, configuration.languageWidth)
    let newline = broadcast(
      imageNewline.asType(projected.dtype),
      to: [
        outputRows, 1, configuration.languageWidth,
      ])
    let image = concatenated([projectedRows, newline], axis: 1)
      .reshaped(-1, configuration.languageWidth)
    return concatenated([
      imageStart.asType(projected.dtype).expandedDimensions(axis: 0),
      image,
      imageEnd.asType(projected.dtype).expandedDimensions(axis: 0),
    ])
  }
}

// MARK: - DeepseekV41VisionTower

final class DeepseekV41VisionTower: Module {
  @ModuleInfo(key: "patch_embed") var patchEmbed: DeepseekV41PatchEmbed
  let blocks: [DeepseekV41VisionBlock]
  let norm: RMSNorm

  private let headWidth: Int
  private let theta: Float

  init(_ configuration: DeepseekV41VisionGeometry) {
    _patchEmbed.wrappedValue = DeepseekV41PatchEmbed(configuration)
    blocks = (0..<configuration.depth).map { _ in DeepseekV41VisionBlock(configuration) }
    norm = RMSNorm(dimensions: configuration.width, eps: VisionLayout.normalizationEpsilon)
    headWidth = configuration.width / configuration.heads
    theta = configuration.theta
  }

  func callAsFunction(_ patches: MLXArray, rows: Int, columns: Int) -> MLXArray {
    let rotation = DeepseekV41VisionRoPE(
      rows: rows, columns: columns, width: headWidth, theta: theta)
    var features = patchEmbed(patches)
    for block in blocks { features = block(features, rotation: rotation) }
    return norm(features)
  }
}

// MARK: - DeepseekV41PatchEmbed

final class DeepseekV41PatchEmbed: Module {
  @ModuleInfo var proj: Linear

  init(_ configuration: DeepseekV41VisionGeometry) {
    _proj.wrappedValue = Linear(configuration.patchWidth, configuration.width)
  }

  func callAsFunction(_ patches: MLXArray) -> MLXArray {
    proj(patches.reshaped(patches.dim(0), -1))
  }
}

// MARK: - DeepseekV41VisionRoPE

struct DeepseekV41VisionRoPE {
  let cosines: MLXArray
  let sines: MLXArray

  init(rows: Int, columns: Int, width: Int, theta: Float) {
    let axisWidth = width / VisionLayout.coordinateAxes
    let exponents =
      (MLXArray.arange(axisWidth / VisionLayout.pair).asType(.float32) * VisionLayout.pair)
      / Float(axisWidth)
    let inverse = 1 / pow(MLXArray(theta), exponents)
    let vertical = MLXArray.arange(rows).asType(.float32).reshaped(rows, 1, 1) * inverse
    let horizontal = MLXArray.arange(columns).asType(.float32).reshaped(1, columns, 1) * inverse
    let shape = [rows, columns, axisWidth / VisionLayout.pair]
    let frequencies = concatenated(
      [broadcast(vertical, to: shape), broadcast(horizontal, to: shape)], axis: -1
    ).reshaped(rows * columns, 1, axisWidth)
    cosines = cos(frequencies)
    sines = sin(frequencies)
  }

  func callAsFunction(_ values: MLXArray) -> MLXArray {
    let halves = values.asType(.float32).split(parts: VisionLayout.pair, axis: -1)
    return concatenated(
      [halves[0] * cosines - halves[1] * sines, halves[1] * cosines + halves[0] * sines],
      axis: -1
    ).asType(values.dtype)
  }
}

// MARK: - DeepseekV41VisionBlock

final class DeepseekV41VisionBlock: Module {
  let norm1: RMSNorm
  let attn: DeepseekV41VisionAttention
  let norm2: RMSNorm
  let mlp: DeepseekV41VisionMLP

  init(_ configuration: DeepseekV41VisionGeometry) {
    norm1 = RMSNorm(dimensions: configuration.width, eps: VisionLayout.normalizationEpsilon)
    norm2 = RMSNorm(dimensions: configuration.width, eps: VisionLayout.normalizationEpsilon)
    attn = DeepseekV41VisionAttention(configuration)
    mlp = DeepseekV41VisionMLP(configuration)
  }

  func callAsFunction(_ features: MLXArray, rotation: DeepseekV41VisionRoPE) -> MLXArray {
    let residual = features + attn(norm1(features), rotation: rotation)
    return residual + mlp(norm2(residual))
  }
}

// MARK: - DeepseekV41VisionAttention

final class DeepseekV41VisionAttention: Module {
  @ModuleInfo var wqkv: Linear
  @ModuleInfo var wo: Linear
  private let heads: Int
  private let scale: Float

  init(_ configuration: DeepseekV41VisionGeometry) {
    _wqkv.wrappedValue = Linear(
      configuration.width, VisionLayout.attentionProjections * configuration.width)
    _wo.wrappedValue = Linear(configuration.width, configuration.width)
    heads = configuration.heads
    scale = 1 / sqrt(Float(configuration.width / heads))
  }

  func callAsFunction(_ features: MLXArray, rotation: DeepseekV41VisionRoPE) -> MLXArray {
    let count = features.dim(0)
    let valueIndex = 2
    let widthAxis = 2
    let parts = wqkv(features).split(parts: VisionLayout.attentionProjections, axis: -1)
    let projected = parts.map { part in
      part.reshaped(count, heads, -1)
    }
    let query = rotation(projected[0]).transposed(1, 0, widthAxis).expandedDimensions(axis: 0)
    let key = rotation(projected[1]).transposed(1, 0, widthAxis).expandedDimensions(axis: 0)
    let value = projected[valueIndex].transposed(1, 0, widthAxis).expandedDimensions(axis: 0)
    let attended = MLXFast.scaledDotProductAttention(
      queries: query, keys: key, values: value, scale: scale, mask: .none)
    return wo(attended[0].transposed(1, 0, widthAxis).reshaped(count, -1))
  }
}

// MARK: - DeepseekV41VisionMLP

final class DeepseekV41VisionMLP: Module {
  @ModuleInfo var w1: Linear
  @ModuleInfo var w2: Linear

  init(_ configuration: DeepseekV41VisionGeometry) {
    _w1.wrappedValue = Linear(
      configuration.width, VisionLayout.pair * configuration.intermediate, bias: false)
    _w2.wrappedValue = Linear(configuration.intermediate, configuration.width, bias: false)
  }

  func callAsFunction(_ features: MLXArray) -> MLXArray {
    let projected = w1(features).split(parts: VisionLayout.pair, axis: -1)
    return w2(silu(projected[0]) * projected[1])
  }
}

// MARK: - DeepseekV41Aligner

final class DeepseekV41Aligner: Module {
  @ModuleInfo var w1: Linear
  @ModuleInfo var w2: Linear
  private let ratio: Int

  init(_ configuration: DeepseekV41VisionGeometry) {
    _w1.wrappedValue = Linear(configuration.mergeWidth, configuration.languageWidth)
    _w2.wrappedValue = Linear(configuration.languageWidth, configuration.languageWidth)
    ratio = configuration.merge
  }

  func callAsFunction(_ features: MLXArray, rows: Int, columns: Int) -> MLXArray {
    w2(geluApproximate(w1(Self.merge(features, rows: rows, columns: columns, ratio: ratio))))
  }

  /// Group each spatial block in channel-major order and zero-fill edge blocks.
  static func merge(_ features: MLXArray, rows: Int, columns: Int, ratio: Int) -> MLXArray {
    let outRows = (rows - 1) / ratio + 1
    let outColumns = (columns - 1) / ratio + 1
    let channels = features.dim(-1)
    let grid = padded(
      features.reshaped(rows, columns, channels),
      widths: [[0, outRows * ratio - rows], [0, outColumns * ratio - columns], 0])
    let column = 2
    let columnOffset = 3
    let channel = 4
    return grid.reshaped(outRows, ratio, outColumns, ratio, channels)
      .transposed(0, column, channel, 1, columnOffset)
      .reshaped(outRows * outColumns, -1)
  }
}
