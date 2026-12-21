//
//  Glm4VPositionEmbeddings.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

/// The GLM-4V tower adds a learned square grid to the normalized patch embeddings.
/// mlx-vlm's grid_sample uses bilinear weights and zero padding at half-pixel centers.
final class Glm4VPositionEmbeddings: Module, GlmImagePositions {
  enum Sampling {
    case bilinearZero
    case bicubicBorder
  }

  private static let center: Float = 0.5
  let side: Int
  private let sampling: Sampling
  @ModuleInfo(key: "position_embedding") var positions: Embedding

  init(side: Int, width: Int, sampling: Sampling) {
    self.side = side
    self.sampling = sampling
    _positions.wrappedValue = Embedding(embeddingCount: side * side, dimensions: width)
  }

  func callAsFunction(_ coordinates: MLXArray, frame: THW) -> MLXArray {
    switch sampling {
    case .bilinearZero: bilinearZero(coordinates, frame: frame)
    case .bicubicBorder: bicubicBorder(coordinates, frame: frame)
    }
  }

  private func bilinearZero(_ coordinates: MLXArray, frame: THW) -> MLXArray {
    let row =
      (coordinates[0..., 0].asType(.float32) + Self.center) * Float(side) / Float(frame.h)
      - Self.center
    let col =
      (coordinates[0..., 1].asType(.float32) + Self.center) * Float(side) / Float(frame.w)
      - Self.center
    let top = MLX.floor(row)
    let left = MLX.floor(col)
    let dy = (row - top).expandedDimensions(axis: -1)
    let dx = (col - left).expandedDimensions(axis: -1)
    func sample(_ y: MLXArray, _ x: MLXArray) -> MLXArray {
      let yy = clip(y, min: 0, max: side - 1)
      let xx = clip(x, min: 0, max: side - 1)
      let valid = logicalAnd(y .== yy, x .== xx).expandedDimensions(axis: -1)
      let index = (yy * Float(side) + xx).asType(.int32)
      return MLX.where(valid, positions(index).asType(.float32), 0)
    }
    let first = sample(top, left) * (1 - dx) + sample(top, left + 1) * dx
    let last = sample(top + 1, left) * (1 - dx) + sample(top + 1, left + 1) * dx
    return first * (1 - dy) + last * dy
  }

  private func bicubicBorder(_ coordinates: MLXArray, frame: THW) -> MLXArray {
    let weight = positions.weight
    let table = weight.asType(.float32).reshaped(side, side, weight.dim(1))
    let horizontal = cubicResize(table.swappedAxes(0, 1), length: frame.w)
      .swappedAxes(0, 1)
    let grid = cubicResize(horizontal, length: frame.h).reshaped(frame.h * frame.w, -1)
    let indices = (coordinates[0..., 0] * frame.w + coordinates[0..., 1]).asType(.int32)
    return grid[indices].asType(weight.dtype)
  }

  private func cubicResize(_ input: MLXArray, length: Int) -> MLXArray {
    let centers =
      (MLXArray(0..<length).asType(.float32) + Self.center)
      * Float(input.dim(0)) / Float(length) - Self.center
    let origins = MLX.floor(centers)
    func sample(_ tap: Int) -> MLXArray {
      let index = origins + Float(tap)
      let weights = cubicWeight(MLX.abs(centers - index)).reshaped(length, 1, 1)
      let bounded = clip(index, min: 0, max: input.dim(0) - 1).asType(.int32)
      return input[bounded] * weights
    }
    return sample(-1) + sample(0) + sample(1) + sample(Glm4VLimits.outerTap)
  }

  private func cubicWeight(_ distance: MLXArray) -> MLXArray {
    let coefficient: Float = -0.75
    let square: Float = 2
    let cube: Float = 3
    let outerSlope: Float = 5
    let outerShift: Float = 8
    let outerOffset: Float = 4
    let inner = ((coefficient + square) * distance - (coefficient + cube)) * distance * distance + 1
    let outer =
      ((coefficient * distance - outerSlope * coefficient) * distance + outerShift * coefficient)
      * distance - outerOffset * coefficient
    return MLX.where(distance .<= 1, inner, MLX.where(distance .< square, outer, 0))
  }
}
