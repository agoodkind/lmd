//
//  InklingVisionModel.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let defaultEpsilon: Float = 1e-6
private let alignment = 64
private let heightAxis = 2
private let widthAxis = 3
private let channelAxis = 4
private let patchRank = 5

struct InklingVisionConfiguration: Decodable, Sendable {
  let patchSize: Int
  let temporalPatchSize: Int
  let channels: Int
  let layerCount: Int
  let epsilon: Float

  enum CodingKeys: String, CodingKey {
    case patchSize = "patch_size"
    case temporalPatchSize = "temporal_patch_size"
    case channels = "num_channels"
    case layerCount = "n_layers"
    case epsilon = "rms_norm_eps"
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    patchSize = try values.decode(Int.self, forKey: .patchSize)
    temporalPatchSize = try values.decode(Int.self, forKey: .temporalPatchSize)
    channels = try values.decode(Int.self, forKey: .channels)
    layerCount = try values.decode(Int.self, forKey: .layerCount)
    epsilon = try values.decodeIfPresent(Float.self, forKey: .epsilon) ?? defaultEpsilon
  }
}

// MARK: - InklingVisionStage

struct InklingVisionStage: Equatable {
  let temporalFold: Int
  let spatialFold: Int
  let inputWidth: Int
  let outputWidth: Int
  let normalize: Bool
}

// MARK: - InklingVisionLayout

enum InklingVisionLayout {
  private struct Scale {
    let frames: Int
    let side: Int
    let channels: Int
    let reduction: Double
  }

  static func stages(_ settings: InklingVisionConfiguration, textWidth: Int) throws
    -> [InklingVisionStage]
  {
    guard settings.patchSize > 0, settings.temporalPatchSize > 0, settings.channels > 0,
      settings.layerCount > 0, textWidth > 0,
      settings.epsilon.isFinite, settings.epsilon > 0
    else {
      throw ModelFactoryError.invalidConfiguration("Check the Inkling vision dimensions.")
    }

    let elements = try product([
      settings.temporalPatchSize, settings.patchSize, settings.patchSize, settings.channels,
    ])
    func scale(frames: Int, side: Int) throws -> Scale {
      let reduction = try product([frames, side, side])
      let pixelElements = try product([reduction, settings.channels])
      let channels = try product([(pixelElements - 1) / alignment + 1, alignment])
      return Scale(
        frames: frames, side: side, channels: channels, reduction: log(Double(reduction)))
    }
    var scales = [Scale(frames: 1, side: 1, channels: settings.channels, reduction: 0)]
    for side in partialProducts(settings.patchSize) {
      scales.append(try scale(frames: 1, side: side))
    }
    for frames in partialProducts(settings.temporalPatchSize) {
      scales.append(try scale(frames: frames, side: settings.patchSize))
    }
    let ideal = (0...settings.layerCount).map { layer in
      Double(layer) * log(Double(elements)) / Double(settings.layerCount)
    }
    let selected = chooseScales(scales.map(\.reduction), ideal: ideal)

    return try (0..<settings.layerCount).map { index in
      let from = scales[selected[index]]
      let to = scales[selected[index + 1]]
      let temporalFold = to.frames / from.frames
      let spatialFold = to.side / from.side
      let input = try product([temporalFold, spatialFold, spatialFold, from.channels])
      let normalize = index < settings.layerCount - 1
      let output = normalize ? to.channels : textWidth
      _ = try product([input, output])
      return InklingVisionStage(
        temporalFold: temporalFold,
        spatialFold: spatialFold,
        inputWidth: input,
        outputWidth: output,
        normalize: normalize)
    }
  }

  private static func product(_ factors: [Int]) throws -> Int {
    var result = 1
    for factor in factors {
      guard factor > 0, factor <= Int(Int32.max) / result else {
        throw ModelFactoryError.invalidConfiguration(
          "Inkling vision dimensions exceed the tensor limit.")
      }
      result *= factor
    }
    return result
  }

  private static func partialProducts(_ size: Int) -> [Int] {
    var remaining = size
    var factors: [Int] = []
    var divisor = 2
    while divisor <= remaining / divisor {
      while remaining.isMultiple(of: divisor) {
        factors.append(divisor)
        remaining /= divisor
      }
      divisor += 1
    }
    if remaining > 1 { factors.append(remaining) }
    var product = 1
    return factors.reversed().map { factor in
      product *= factor
      return product
    }
  }

  private static func chooseScales(_ scales: [Double], ideal: [Double]) -> [Int] {
    let last = scales.count - 1
    if ideal.count >= scales.count {
      var result = ideal.map { goal in
        scales.indices.dropFirst().reduce(0) { best, candidate in
          abs(scales[candidate] - goal) < abs(scales[best] - goal) ? candidate : best
        }
      }
      result[0] = 0
      result[result.count - 1] = last
      return result
    }

    // The costs are distances between two ordered lists. An optimal assignment
    // uses increasing scale indices and can reserve the first and last scale.
    var previous = Array(repeating: Double.infinity, count: scales.count)
    previous[0] = 0
    var parents: [[Int]] = []
    for target in ideal.dropFirst() {
      var current = Array(repeating: Double.infinity, count: scales.count)
      var parent = Array(repeating: 0, count: scales.count)
      var best = 0
      for index in 1...last {
        if previous[index - 1] < previous[best] { best = index - 1 }
        current[index] = previous[best] + abs(scales[index] - target)
        parent[index] = best
      }
      previous = current
      parents.append(parent)
    }
    var result = [last]
    var index = last
    for parent in parents.reversed() {
      index = parent[index]
      result.append(index)
    }
    return Array(result.reversed())
  }
}

// MARK: - InklingVisionEncoderLayer

private final class InklingVisionEncoderLayer: Module {
  let stage: InklingVisionStage
  @ModuleInfo(key: "projection") var projection: Linear
  @ModuleInfo(key: "layer_norm") var norm: RMSNorm?

  init(stage: InklingVisionStage, epsilon: Float) {
    self.stage = stage
    _projection.wrappedValue = Linear(stage.inputWidth, stage.outputWidth, bias: false)
    if stage.normalize {
      _norm.wrappedValue = RMSNorm(dimensions: stage.outputWidth, eps: epsilon)
    }
    super.init()
  }

  func callAsFunction(_ input: MLXArray) -> MLXArray {
    let batch = input.dim(0)
    let temporal = stage.temporalFold
    let spatial = stage.spatialFold
    let frames = input.dim(1) / temporal
    let height = input.dim(heightAxis) / spatial
    let width = input.dim(widthAxis) / spatial
    let gridHeight = 3
    let gridWidth = 5
    let foldedTime = 2
    let foldedHeight = 4
    let foldedWidth = 6
    let features = 7
    let folded = input.reshaped(
      batch, frames, temporal, height, spatial, width, spatial, input.dim(channelAxis)
    )
    .transposed(0, 1, gridHeight, gridWidth, foldedTime, foldedHeight, foldedWidth, features)
    .reshaped(batch, frames, height, width, stage.inputWidth)
    let projected = projection(folded)
    guard let norm else { return projected }
    return gelu(norm(projected))
  }
}

// MARK: - InklingVisionModel

/// First-generation Inkling uses a hierarchy of folding projections to emit one
/// language embedding per spatiotemporal patch.
final class InklingVisionModel: Module {
  private let settings: InklingVisionConfiguration
  private let textWidth: Int
  @ModuleInfo(key: "encoder_layers") private var layers: [InklingVisionEncoderLayer]
  @ModuleInfo(key: "final_norm") private var norm: RMSNorm

  init(_ settings: InklingVisionConfiguration, textWidth: Int) throws {
    let stages = try InklingVisionLayout.stages(settings, textWidth: textWidth)
    self.settings = settings
    self.textWidth = textWidth
    _layers.wrappedValue = stages.map { stage in
      InklingVisionEncoderLayer(stage: stage, epsilon: settings.epsilon)
    }
    _norm.wrappedValue = RMSNorm(dimensions: textWidth, eps: settings.epsilon)
    super.init()
  }

  /// Accepts floating point patches in [patch, time, height, width, channel] order.
  func callAsFunction(_ patches: MLXArray) throws -> MLXArray {
    guard patches.ndim == patchRank, patches.dim(0) > 0,
      Array(patches.shape.dropFirst())
        == [
          settings.temporalPatchSize, settings.patchSize, settings.patchSize,
          settings.channels,
        ],
      [.float16, .bfloat16, .float32].contains(patches.dtype)
    else {
      throw VLMError.processing("Check the Inkling vision patch dimensions and precision.")
    }
    var hidden = patches
    for layer in layers { hidden = layer(hidden) }
    return norm(hidden).reshaped(patches.dim(0), textWidth)
  }
}
