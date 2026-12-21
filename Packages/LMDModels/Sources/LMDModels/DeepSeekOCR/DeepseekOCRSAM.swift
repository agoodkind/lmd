//
//  DeepseekOCRSAM.swift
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

private typealias SAM = DeepseekOCRConfiguration.SAM
private typealias CLIP = DeepseekOCRConfiguration.CLIP

private func resizePositionGrid(_ input: MLXArray, to side: Int) -> MLXArray {
  let original = input.dim(1)
  guard original != side else { return input }
  let weights = EmbeddingGemma2ImageProcessor.bicubicWeights(input: original, output: side)
  let channels = input.asType(.float32).transposed(axes: OCRShape.channelsFirst)
  return matmul(matmul(weights, channels), weights.T)
    .transposed(axes: OCRShape.channelsLast).asType(input.dtype)
}

private func resizeRelativePositions(_ input: MLXArray, count: Int) -> MLXArray {
  let original = input.dim(0)
  guard original != count else { return input }
  let scale = Float(original) / Float(count)
  let coordinates = MLXArray(
    (0..<count).map { index in
      min(
        Float(original - 1),
        max(0, (Float(index) + OCRShape.halfPixel) * scale - OCRShape.halfPixel))
    })
  let low = floor(coordinates).asType(.int32)
  let high = minimum(low + 1, original - 1)
  let fraction = (coordinates - low.asType(.float32)).expandedDimensions(axis: -1)
  let lower = input[low].asType(.float32)
  let upper = input[high].asType(.float32)
  return (lower * (1 - fraction) + upper * fraction).asType(input.dtype)
}

// MARK: - AttentionHeads

private struct AttentionHeads {
  let queries: MLXArray
  let keys: MLXArray
  let values: MLXArray
}

private func splitHeads(_ input: MLXArray, heads: Int) -> AttentionHeads {
  let parts = input.reshaped(
    input.dim(0),
    -1,
    OCRShape.projectionCount,
    heads,
    input.dim(-1) / (OCRShape.projectionCount * heads)
  )
  .transposed(axes: OCRShape.projectionFirst)
  return AttentionHeads(queries: parts[0], keys: parts[1], values: parts[OCRShape.valueIndex])
}

// MARK: - SAMPatchEmbedding

private final class SAMPatchEmbedding: Module {
  let proj: Conv2d

  init(_ width: Int) {
    proj = Conv2d(
      inputChannels: OCRShape.channels,
      outputChannels: width,
      kernelSize: IntOrPair(OCRShape.samPatchSize),
      stride: IntOrPair(OCRShape.samPatchSize))
  }
}

// MARK: - SAMAttention

private final class SAMAttention: Module {
  let qkv: Linear
  let proj: Linear
  @ParameterInfo(key: "rel_pos_h") var relPosH: MLXArray
  @ParameterInfo(key: "rel_pos_w") var relPosW: MLXArray
  let heads: Int

  init(_ config: SAM, side: Int) {
    heads = config.heads
    qkv = Linear(config.width, OCRShape.projectionCount * config.width)
    proj = Linear(config.width, config.width)
    let shape = [OCRShape.pair * side - 1, config.width / config.heads]
    _relPosH.wrappedValue = MLXArray.zeros(shape)
    _relPosW.wrappedValue = MLXArray.zeros(shape)
  }

  func callAsFunction(_ input: MLXArray) throws -> MLXArray {
    let side = input.dim(1)
    let count = side * side
    let split = splitHeads(qkv(input), heads: heads)
    let positions = MLXArray(0..<side)
    let offsets = positions[0..., .newAxis] - positions[.newAxis, 0...] + (side - 1)
    let heights = resizeRelativePositions(relPosH, count: OCRShape.pair * side - 1)[offsets]
    let widths = resizeRelativePositions(relPosW, count: OCRShape.pair * side - 1)[offsets]
    // A 1024-pixel page has 4096 global keys. Bound each relative bias to 8M elements.
    let step = max(
      1, DeepseekOCR2VisionConfiguration.samScoreElements / (input.dim(0) * heads * count))
    var blocks = [MLXArray]()
    for start in stride(from: 0, to: count, by: step) {
      try Task.checkCancellation()
      let range = start..<min(start + step, count)
      let queries = split.queries[.ellipsis, range, 0...]
      let rows = MLXArray(range.map { Int32($0 / side) })
      let columns = MLXArray(range.map { Int32($0 % side) })
      let vertical = einsum("bhqd,qkd->bhqk", queries, heights[rows])
      let horizontal = einsum("bhqd,qkd->bhqk", queries, widths[columns])
      let bias = (vertical[.ellipsis, .newAxis] + horizontal[.ellipsis, .newAxis, 0...])
        .reshaped(input.dim(0), heads, range.count, count)
      let output = MLXFast.scaledDotProductAttention(
        queries: queries,
        keys: split.keys,
        values: split.values,
        scale: 1 / sqrt(Float(split.queries.dim(-1))),
        mask: .array(bias))
      try checkedEval(output)
      blocks.append(output)
    }
    return proj(
      concatenated(blocks, axis: OCRShape.sequenceAxis).transposed(axes: OCRShape.headsFirst)
        .reshaped(
          input.shape))
  }
}

// MARK: - SAMMLP

private final class SAMMLP: Module {
  let lin1: Linear
  let lin2: Linear

  init(_ width: Int) {
    lin1 = Linear(width, width * OCRShape.hiddenExpansion)
    lin2 = Linear(width * OCRShape.hiddenExpansion, width)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    lin2(gelu(lin1(x)))
  }
}

// MARK: - SAMBlock

private final class SAMBlock: Module {
  let norm1: LayerNorm
  let norm2: LayerNorm
  let attn: SAMAttention
  let mlp: SAMMLP
  let window: Int

  init(_ config: SAM, side: Int, index: Int) {
    let local = !config.globalAttnIndexes.contains(index)
    window = local ? config.window : 0
    norm1 = LayerNorm(dimensions: config.width, eps: OCRShape.epsilon)
    norm2 = LayerNorm(dimensions: config.width, eps: OCRShape.epsilon)
    attn = SAMAttention(config, side: local ? config.window : side)
    mlp = SAMMLP(config.width)
  }

  func callAsFunction(_ input: MLXArray) throws -> MLXArray {
    var x = norm1(input)
    if window > 0 {
      let side = input.dim(1)
      let width = input.dim(-1)
      let tiles = (side + window - 1) / window
      let pad = tiles * window - side
      if pad > 0 { x = padded(x, widths: [0, [0, pad], [0, pad], 0]) }
      let regions =
        x
        .reshaped(1, tiles, window, tiles, window, width)
        .transposed(axes: OCRShape.windowRows)
        .reshaped(-1, window, window, width)
      let attended = try attn(regions)
      x =
        attended
        .reshaped(1, tiles, tiles, window, window, width)
        .transposed(axes: OCRShape.windowRows)
        .reshaped(1, side + pad, side + pad, width)
      x = x[0..., ..<side, ..<side, 0...]
    } else {
      x = try attn(x)
    }
    let hidden = input + x
    return hidden + mlp(norm2(hidden))
  }
}

// MARK: - DeepseekOCRSAM

final class DeepseekOCRSAM: Module {
  @ModuleInfo(key: "patch_embed") private var patchEmbed: SAMPatchEmbedding
  @ParameterInfo(key: "pos_embed") private var posEmbed: MLXArray
  private let blocks: [SAMBlock]
  private let neck: [any UnaryLayer]
  @ModuleInfo(key: "net_2") private var net2: Conv2d
  @ModuleInfo(key: "net_3") private var net3: Conv2d

  convenience init(_ configuration: DeepseekOCRConfiguration) {
    self.init(
      configuration.sam,
      imageSize: configuration.imageSize,
      outputChannels: configuration.sam.downsampleChannels[1])
  }

  init(_ config: DeepseekOCRConfiguration.SAM, imageSize: Int, outputChannels: Int) {
    let side = imageSize / OCRShape.samPatchSize
    _patchEmbed.wrappedValue = SAMPatchEmbedding(config.width)
    _posEmbed.wrappedValue = MLXArray.zeros([1, side, side, config.width])
    blocks = (0..<config.layers).map { SAMBlock(config, side: side, index: $0) }
    neck = [
      Conv2d(inputChannels: config.width, outputChannels: config.neck, kernelSize: 1, bias: false),
      LayerNorm(dimensions: config.neck, eps: OCRShape.epsilon),
      Conv2d(
        inputChannels: config.neck,
        outputChannels: config.neck,
        kernelSize: IntOrPair(OCRShape.kernel),
        padding: 1,
        bias: false),
      LayerNorm(dimensions: config.neck, eps: OCRShape.epsilon),
    ]
    let down = config.downsampleChannels
    _net2.wrappedValue = Conv2d(
      inputChannels: config.neck,
      outputChannels: down[0],
      kernelSize: IntOrPair(OCRShape.kernel),
      stride: IntOrPair(OCRShape.downsampleStride),
      padding: 1,
      bias: false)
    _net3.wrappedValue = Conv2d(
      inputChannels: down[0],
      outputChannels: outputChannels,
      kernelSize: IntOrPair(OCRShape.kernel),
      stride: IntOrPair(OCRShape.downsampleStride),
      padding: 1,
      bias: false)
  }

  func callAsFunction(_ image: MLXArray) throws -> MLXArray {
    var x = patchEmbed.proj(image.asType(patchEmbed.proj.weight.dtype))
    x += resizePositionGrid(posEmbed, to: x.dim(1))
    for layer in blocks { x = try layer(x) }
    for layer in neck { x = layer(x) }
    return net3(net2(x))
  }
}

// MARK: - CLIPAttention

private final class CLIPAttention: Module {
  @ModuleInfo(key: "qkv_proj") var qkvProj: Linear
  @ModuleInfo(key: "out_proj") var outProj: Linear
  let heads: Int

  init(_ config: CLIP) {
    _qkvProj.wrappedValue = Linear(config.width, OCRShape.projectionCount * config.width)
    _outProj.wrappedValue = Linear(config.width, config.width)
    heads = config.heads
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let split = splitHeads(qkvProj(x), heads: heads)
    let output = MLXFast.scaledDotProductAttention(
      queries: split.queries,
      keys: split.keys,
      values: split.values,
      scale: 1 / sqrt(Float(split.queries.dim(-1))),
      mask: .none)
    return outProj(output.transposed(axes: OCRShape.headsFirst).reshaped(x.shape))
  }
}

// MARK: - CLIPMLP

private final class CLIPMLP: Module {
  let fc1: Linear
  let fc2: Linear

  init(_ width: Int) {
    fc1 = Linear(width, OCRShape.hiddenExpansion * width)
    fc2 = Linear(OCRShape.hiddenExpansion * width, width)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let hidden = fc1(x)
    return fc2(hidden * sigmoid(hidden * Float(OCRShape.geluScale)))
  }
}

// MARK: - CLIPBlock

private final class CLIPBlock: Module {
  @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
  @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
  @ModuleInfo(key: "self_attn") var selfAttn: CLIPAttention
  let mlp: CLIPMLP

  init(_ config: CLIP) {
    _layerNorm1.wrappedValue = LayerNorm(dimensions: config.width, eps: OCRShape.epsilon)
    _layerNorm2.wrappedValue = LayerNorm(dimensions: config.width, eps: OCRShape.epsilon)
    _selfAttn.wrappedValue = CLIPAttention(config)
    mlp = CLIPMLP(config.width)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let hidden = x + selfAttn(layerNorm1(x))
    return hidden + mlp(layerNorm2(hidden))
  }
}

// MARK: - CLIPTransformer

private final class CLIPTransformer: Module {
  let layers: [CLIPBlock]

  init(_ config: CLIP) {
    layers = (0..<config.layers).map { _ in CLIPBlock(config) }
  }
}

// MARK: - CLIPEmbeddings

private final class CLIPEmbeddings: Module {
  @ParameterInfo(key: "class_embedding") var classEmbedding: MLXArray
  @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding
  // The checkpoint includes this convolution. OCR supplies the SAM features directly to CLIP.
  @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d

  init(_ config: CLIP) {
    let side = config.imageSize / config.patchSize
    _classEmbedding.wrappedValue = MLXArray.zeros([config.width])
    _positionEmbedding.wrappedValue = Embedding(
      embeddingCount: side * side + 1, dimensions: config.width)
    _patchEmbedding.wrappedValue = Conv2d(
      inputChannels: OCRShape.channels,
      outputChannels: config.width,
      kernelSize: IntOrPair(OCRShape.clipPatchSize),
      stride: IntOrPair(OCRShape.clipPatchSize),
      bias: false)
  }
}

// MARK: - DeepseekOCRCLIP

final class DeepseekOCRCLIP: Module {
  private let embeddings: CLIPEmbeddings
  @ModuleInfo(key: "pre_layrnorm") private var preLayerNorm: LayerNorm
  private let transformer: CLIPTransformer

  init(_ config: DeepseekOCRConfiguration.CLIP) {
    embeddings = CLIPEmbeddings(config)
    _preLayerNorm.wrappedValue = LayerNorm(dimensions: config.width, eps: OCRShape.clipEpsilon)
    transformer = CLIPTransformer(config)
  }

  func callAsFunction(_ patches: MLXArray) throws -> MLXArray {
    let cls = embeddings.classEmbedding.reshaped(1, 1, -1)
    let weight = embeddings.positionEmbedding.weight
    let original = Int(sqrt(Double(weight.dim(0) - 1)))
    let side = Int(sqrt(Double(patches.dim(1))))
    let positions: MLXArray
    if original == side {
      positions = weight
    } else {
      let grid = weight[1..., 0...].reshaped(1, original, original, -1)
      let resized = resizePositionGrid(grid, to: side).reshaped(side * side, -1)
      positions = concatenated([weight[..<1, 0...], resized], axis: 0)
    }
    let input = concatenated([cls, patches], axis: 1) + positions
    var x = preLayerNorm(input)
    for block in transformer.layers {
      try Task.checkCancellation()
      x = block(x)
    }
    return x[0..., 1..., 0...]
  }
}
