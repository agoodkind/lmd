//
//  DotsVision.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//
//  This implementation adapts mlx-vlm's models/dots_ocr.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

// MARK: - DotsRMSNorm

/// DOTS normalizes in float32 and applies the scale after rounding back to the input precision.
private final class DotsRMSNorm: Module, UnaryLayer {
  let weight: MLXArray
  let eps: Float

  init(_ config: DotsOcrConfiguration.Vision) {
    weight = MLXArray.ones([config.width])
    eps = config.eps
  }

  func callAsFunction(_ input: MLXArray) -> MLXArray {
    let x = input.asType(.float32)
    let reduced = (x * x).mean(axis: -1, keepDims: true)
    return (x * rsqrt(reduced + eps)).asType(input.dtype) * weight.asType(input.dtype)
  }
}

// MARK: - DotsPatchifier

private final class DotsPatchifier: Module, UnaryLayer {
  let proj: Conv2d
  let norm: DotsRMSNorm
  let config: DotsOcrConfiguration.Vision

  init(_ config: DotsOcrConfiguration.Vision) {
    self.config = config
    proj = Conv2d(
      inputChannels: DotsLayout.channels,
      outputChannels: config.width,
      kernelSize: IntOrPair(config.patch),
      stride: IntOrPair(config.patch),
      bias: true)
    norm = DotsRMSNorm(config)
  }

  func callAsFunction(_ pixels: MLXArray) -> MLXArray {
    let input = pixels.asType(proj.weight.dtype)
      .reshaped(-1, DotsLayout.channels, config.temporal, config.patch, config.patch)
    let heightAxis = 2
    let widthAxis = 3
    let image = input[0..., 0..., 0, 0..., 0...].transposed(0, heightAxis, widthAxis, 1)
    return norm(proj(image).reshaped(-1, config.width))
  }
}

// MARK: - DotsPatchEmbed

private final class DotsPatchEmbed: Module {
  let patchifier: DotsPatchifier

  init(_ config: DotsOcrConfiguration.Vision) {
    patchifier = DotsPatchifier(config)
  }
}

// MARK: - DotsSwiGLU

private final class DotsSwiGLU: Module, UnaryLayer {
  @ModuleInfo var fc1: Linear
  @ModuleInfo var fc2: Linear
  @ModuleInfo var fc3: Linear

  init(_ config: DotsOcrConfiguration.Vision) {
    self.fc1 = Linear(config.width, config.intermediate, bias: config.bias)
    self.fc2 = Linear(config.intermediate, config.width, bias: config.bias)
    self.fc3 = Linear(config.width, config.intermediate, bias: config.bias)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    fc2(silu(fc1(x)) * fc3(x))
  }
}

// MARK: - DotsBlock

private final class DotsBlock: Module {
  let attn: Qwen2Vision.Attention
  let norm1: DotsRMSNorm
  let norm2: DotsRMSNorm
  let mlp: DotsSwiGLU

  init(_ config: DotsOcrConfiguration.Vision) {
    attn = Qwen2Vision.Attention(
      dims: config.width,
      numHeads: config.heads,
      bias: config.bias)
    norm1 = DotsRMSNorm(config)
    norm2 = DotsRMSNorm(config)
    mlp = DotsSwiGLU(config)
  }

  func callAsFunction(_ x: MLXArray, frames: [THW], frequencies: MLXArray) -> MLXArray {
    let attended =
      x
      + attn(
        norm1(x),
        frames: frames,
        rotaryPositionEmbedding: frequencies)
    return attended + mlp(norm2(attended))
  }
}

// MARK: - DotsVision

final class DotsVision: Module {
  @ModuleInfo(key: "patch_embed") private var patches: DotsPatchEmbed
  private let rotary: QwenVL.VisionRotaryEmbedding
  private let blocks: [DotsBlock]
  @ModuleInfo(key: "post_trunk_norm") private var postNorm: DotsRMSNorm?
  private let merger: Qwen2Vision.PatchMerger
  private let merge: Int

  init(_ config: DotsOcrConfiguration.Vision) {
    merge = config.merge
    _patches.wrappedValue = DotsPatchEmbed(config)
    let components = 2
    let theta: Float = 10_000
    rotary = QwenVL.VisionRotaryEmbedding(
      dimensions: config.width / config.heads / components, theta: theta)
    blocks = (0..<config.layers).map { _ in DotsBlock(config) }
    if config.postNorm { _postNorm.wrappedValue = DotsRMSNorm(config) }
    merger = Qwen2Vision.PatchMerger(
      dimensions: config.output,
      contextDimensions: config.width,
      spatialMergeSize: config.merge)
  }

  func callAsFunction(_ pixels: MLXArray, frames: [THW]) throws -> MLXArray {
    var hidden = patches.patchifier(pixels)
    let positions = Qwen2Vision.VisionModel.gridFrequencies(
      frames,
      spatialMergeSize: merge,
      rotaryPositionEmbedding: rotary)
    for block in blocks {
      try Task.checkCancellation()
      hidden = block(
        hidden,
        frames: frames,
        frequencies: positions)
    }
    return merger(postNorm?(hidden) ?? hidden)
  }
}
