//
//  Qwen3OmniLanguage.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let qwen3OmniRopeDelta = LMOutput.Key<MLXArray>("qwen3Omni.ropeDelta")

// MARK: - Qwen3OmniExperts

private final class Qwen3OmniExperts: Module, UnaryLayer {
  private static let expertAxis = -2
  @ModuleInfo(key: "gate") var gate: Linear
  @ModuleInfo(key: "switch_mlp") var experts: SwitchGLU
  private let selected: Int
  private let normalizes: Bool

  init(_ config: Qwen3VLMoEConfiguration.TextConfiguration) {
    selected = config.numExpertsPerTok
    normalizes = config.normTopKProb
    _gate.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
    _experts.wrappedValue = SwitchGLU(
      inputDims: config.hiddenSize,
      hiddenDims: config.moeIntermediateSize,
      numExperts: config.numExperts)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let scores = softmax(gate(x), axis: -1, precise: true)
    let cutoff = scores.dim(-1) - selected
    let ids = argPartition(scores, kth: cutoff, axis: -1)[.ellipsis, cutoff...]
    var weights = takeAlong(scores, ids, axis: -1)
    if normalizes { weights /= weights.sum(axis: -1, keepDims: true) }
    return (experts(x, ids) * weights[.ellipsis, .newAxis]).sum(axis: Self.expertAxis)
  }
}

// MARK: - Qwen3OmniDecoder

final class Qwen3OmniDecoder: Module {
  @ModuleInfo(key: "embed_tokens") var embedding: Embedding
  let layers: [RotaryDecoderLayer]
  let norm: RMSNorm

  init(_ config: Qwen3VLMoEConfiguration.TextConfiguration) {
    let epsilon = Float(config.rmsNormEps)
    let layout = RotaryAttentionLayout(
      hiddenSize: config.hiddenSize,
      heads: config.numAttentionHeads,
      keyValueHeads: config.numKeyValueHeads,
      headDimension: config.headDim,
      headNormEpsilon: epsilon)
    _embedding.wrappedValue = Embedding(
      embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
    layers = (0..<config.numHiddenLayers).map { index in
      let sparse =
        config.numExperts > 0 && !config.mlpOnlyLayers.contains(index)
        && (index + 1).isMultiple(of: config.decoderSparseStep)
      let mlp: any UnaryLayer =
        sparse
        ? Qwen3OmniExperts(config)
        : GatedMLP(dimensions: config.hiddenSize, hiddenDimensions: config.intermediateSize)
      return RotaryDecoderLayer(layout, epsilon: epsilon, mlp: mlp)
    }
    norm = RMSNorm(dimensions: config.hiddenSize, eps: epsilon)
  }
}

// MARK: - Qwen3OmniLanguage

final class Qwen3OmniLanguage: Module {
  /// Image or video input for a prompt that starts at position zero.
  struct Media {
    var images: [THW]?
    var videos: [THW]?
    let slots: [Int]
    /// The vision encoder supplies one feature array for each of the first decoder layers.
    let layerFeatures: [MLXArray]
  }

  struct Input {
    /// Use the token embeddings when the prompt has no prepared embeddings.
    var embeddings: MLXArray?
    /// Compute the positions from the tokens and media grids when the caller omits them.
    var positions: MLXArray?
    var media: Media?
  }

  private static let halves = 2
  @ModuleInfo var model: Qwen3OmniDecoder
  @ModuleInfo(key: "lm_head") var lmHead: Linear?
  private let config: Qwen3VLMoEConfiguration
  private let rotary: Qwen3VLLanguage.RotaryEmbedding
  /// Text positions have three equal axes and use ordinary rotary positions.
  private let sequential: RoPE

  init(_ config: Qwen3VLMoEConfiguration) {
    let text = config.textConfiguration
    self.config = config
    rotary = Qwen3VLLanguage.RotaryEmbedding(
      headDim: text.headDim, base: text.ropeTheta, ropeScaling: text.ropeScaling)
    sequential = RoPE(dimensions: text.headDim, traditional: false, base: Float(text.ropeTheta))
    _model.wrappedValue = Qwen3OmniDecoder(text)
    if !text.tieWordEmbeddings {
      _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabSize, bias: false)
    }
  }

  func callAsFunction(
    _ ids: MLXArray,
    input: Input,
    cache: [KVCache]?,
    state previous: LMOutput.State?,
    nextTokenOnly: Bool
  ) -> LMOutput {
    var state = previous ?? .init()
    let media = input.media
    if media != nil { state[qwen3OmniRopeDelta] = nil }
    var hidden = input.embeddings ?? model.embedding(ids)
    let rotate: (MLXArray) -> MLXArray
    if input.positions == nil, let layer = cache?.last, layer.offset > 0,
      let delta = state[qwen3OmniRopeDelta]
    {
      let offset = Self.offset(layer, delta: delta, batch: ids.dim(0))
      rotate = { [sequential] in applyRotaryPosition(sequential, to: $0, offset: offset) }
    } else {
      let grid = input.positions ?? gridPositions(ids, media: media, state: &state)
      rotate = gridRotation(grid, dtype: hidden.dtype)
    }
    let mask = createAttentionMask(h: hidden, cache: cache?.first)
    for (index, layer) in model.layers.enumerated() {
      hidden = layer(hidden, mask: mask, cache: cache?[index], rotate: rotate)
      if let media, index < media.layerFeatures.count {
        let slots = MLXArray(media.slots)
        hidden[0..., slots, 0...] += media.layerFeatures[index]
      }
    }
    hidden = model.norm(hidden)
    if nextTokenOnly {
      hidden = NextTokenProjection.rows(hidden, projection: lmHead ?? model.embedding)
    }
    return LMOutput(logits: lmHead?(hidden) ?? model.embedding.asLinear(hidden), state: state)
  }

  private func gridPositions(
    _ ids: MLXArray, media: Media?, state: inout LMOutput.State
  ) -> MLXArray {
    let (positions, delta) = Qwen3VLLanguage.getRopeIndex(
      inputIds: ids,
      imageGridTHW: media?.images,
      videoGridTHW: media?.videos,
      spatialMergeSize: config.visionConfiguration.spatialMergeSize,
      imageTokenId: config.imageTokenIndex,
      videoTokenId: config.videoTokenIndex,
      visionStartTokenId: config.visionStartTokenId)
    state[qwen3OmniRopeDelta] = delta
    return positions
  }

  private func gridRotation(_ positions: MLXArray, dtype: DType) -> (MLXArray) -> MLXArray {
    let (cosine, sine) = rotary(positionIds: positions, dtype: dtype)
    let (scale, shift) = (cosine.expandedDimensions(axis: 1), sine.expandedDimensions(axis: 1))
    return { x in
      let half = x.dim(-1) / Self.halves
      let turned = concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
      return x * scale + turned * shift
    }
  }

  /// Add the position change from earlier media to the cache position of each row.
  private static func offset(_ layer: any KVCache, delta: MLXArray, batch: Int) -> RoPEOffset {
    let rows: MLXArray
    switch layer.ropeOffset {
    case .batch(let offsets): rows = offsets.asType(.int32).reshaped(-1)
    case .scalar(let offset): rows = MLXArray(Int32(offset))
    }
    let start = rows + delta.asType(.int32).reshaped(-1)
    return .batch(start.size == batch ? start : start.squeezed())
  }
}
