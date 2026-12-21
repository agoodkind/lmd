//
//  Qwen3OmniAudioEncoder.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Qwen3OmniAudioConfiguration: Decodable, Sendable {
  let dModel: Int
  let encoderLayers: Int
  let encoderAttentionHeads: Int
  let encoderFFNDim: Int
  let numMelBins: Int
  let outputDim: Int
  let downsampleHiddenSize: Int
  let activationFunction: String
  let convChunkSize: Int
  let nWindow: Int
  let nWindowInfer: Int
  let maxSourcePositions: Int

  enum CodingKeys: String, CodingKey {
    case dModel = "d_model"
    case encoderLayers = "encoder_layers"
    case encoderAttentionHeads = "encoder_attention_heads"
    case encoderFFNDim = "encoder_ffn_dim"
    case numMelBins = "num_mel_bins"
    case outputDim = "output_dim"
    case downsampleHiddenSize = "downsample_hidden_size"
    case activationFunction = "activation_function"
    case convChunkSize = "conv_chunksize"
    case nWindow = "n_window"
    case nWindowInfer = "n_window_infer"
    case maxSourcePositions = "max_source_positions"
  }
}

// MARK: - Qwen3OmniAudioEncoder

final class Qwen3OmniAudioEncoder: Module {
  private static let framesPerChunk = 100
  private static let convolutionStride = 8
  private let configuration: Qwen3OmniAudioConfiguration
  private let layers: [Qwen3OmniAudioLayer]
  private let conv2d1: Conv2d
  private let conv2d2: Conv2d
  private let conv2d3: Conv2d
  @ModuleInfo(key: "conv_out") private var convOut: Linear
  @ModuleInfo(key: "ln_post") private var postNorm: LayerNorm
  private let proj1: Linear
  private let proj2: Linear

  init(_ configuration: Qwen3OmniAudioConfiguration) throws {
    let width = configuration.dModel
    let heads = configuration.encoderAttentionHeads
    let channels = configuration.downsampleHiddenSize
    let minimumWidth = 4
    let pair = 2
    let stride: IntOrPair = 2
    let kernel: IntOrPair = 3
    guard width >= minimumWidth, width.isMultiple(of: pair), heads > 0,
      width.isMultiple(of: heads),
      configuration.encoderLayers > 0, configuration.encoderFFNDim > 0,
      configuration.numMelBins > 0, configuration.outputDim > 0, channels > 0,
      configuration.activationFunction == "gelu", configuration.convChunkSize > 0,
      configuration.nWindow == Self.framesPerChunk / pair,
      configuration.nWindowInfer >= Self.framesPerChunk,
      configuration.maxSourcePositions >= Self.outputLength(Self.framesPerChunk)
    else {
      throw ModelFactoryError.invalidConfiguration("Check Qwen3 Omni audio encoder geometry.")
    }
    let (projectionWidth, overflow) = Self.outputLength(configuration.numMelBins)
      .multipliedReportingOverflow(by: channels)
    guard !overflow else {
      throw ModelFactoryError.invalidConfiguration("Check Qwen3 Omni audio projection width.")
    }
    self.configuration = configuration
    layers = (0..<configuration.encoderLayers).map { _ in
      Qwen3OmniAudioLayer(configuration)
    }
    conv2d1 = Conv2d(
      inputChannels: 1,
      outputChannels: channels,
      kernelSize: kernel,
      stride: stride,
      padding: 1
    )
    conv2d2 = Conv2d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: kernel,
      stride: stride,
      padding: 1
    )
    conv2d3 = Conv2d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: kernel,
      stride: stride,
      padding: 1
    )
    _convOut.wrappedValue = Linear(projectionWidth, width, bias: false)
    _postNorm.wrappedValue = LayerNorm(dimensions: width)
    proj1 = Linear(width, width)
    proj2 = Linear(width, configuration.outputDim)
    super.init()
  }

  func callAsFunction(_ features: MLXArray, lengths: [Int]) throws -> MLXArray {
    let melRank = 2
    guard features.ndim == melRank, features.dim(0) == configuration.numMelBins, !lengths.isEmpty
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Provide Qwen3 Omni audio as mel bins by frames."
      )
    }
    let (ranges, clipLengths) = try chunks(frames: features.dim(1), lengths: lengths)
    guard let width = ranges.map(\.count).max() else {
      throw ModelFactoryError.invalidConfiguration(
        "Match Qwen3 Omni audio lengths to the mel frames."
      )
    }
    let encodedWidth = Self.outputLength(width)
    let positions = positionEmbedding(count: encodedWidth)
    let groupSize = configuration.convChunkSize
    var embeddings: [MLXArray] = []
    for index in stride(from: 0, to: ranges.count, by: groupSize) {
      try Task.checkCancellation()
      let group = ranges[index..<(index + min(groupSize, ranges.count - index))]
      let batch = stacked(
        group.map { range in
          padded(features[0..., range], widths: [0, [0, width - range.count]])
        }
      ).expandedDimensions(axis: -1)
      let projected = gelu(conv2d3(gelu(conv2d2(gelu(conv2d1(batch))))))
      let timeAxis = 2
      let channelAxis = 3
      let flattened = projected.transposed(0, timeAxis, channelAxis, 1).reshaped(
        group.count,
        encodedWidth,
        -1
      )
      let encoded = convOut(flattened) + positions
      for (row, range) in group.enumerated() {
        embeddings.append(encoded[row, ..<Self.outputLength(range.count), 0...])
      }
    }
    let (window, overflow) = encodedWidth.multipliedReportingOverflow(
      by: configuration.nWindowInfer / Self.framesPerChunk
    )
    guard !overflow else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Qwen3 Omni audio attention window."
      )
    }
    let windows = clipLengths.flatMap { length in
      stride(from: 0, to: length, by: window).map { min(window, length - $0) }
    }
    var hidden = concatenated(embeddings, axis: 0)
    for layer in layers {
      try Task.checkCancellation()
      hidden = layer(hidden, windows: windows)
    }
    return proj2(gelu(proj1(postNorm(hidden))))
  }

  private func chunks(frames: Int, lengths: [Int]) throws -> ([Range<Int>], [Int]) {
    var start = 0
    var ranges: [Range<Int>] = []
    var clipLengths: [Int] = []
    for length in lengths {
      guard length > 0, length <= frames - start else {
        throw ModelFactoryError.invalidConfiguration(
          "Match Qwen3 Omni audio lengths to the mel frames."
        )
      }
      var encodedLength = 0
      let end = start + length
      while start < end {
        let count = min(end - start, Self.framesPerChunk)
        ranges.append(start..<(start + count))
        encodedLength += Self.outputLength(count)
        start += count
      }
      clipLengths.append(encodedLength)
    }
    guard start == frames else {
      throw ModelFactoryError.invalidConfiguration(
        "Match Qwen3 Omni audio lengths to the mel frames."
      )
    }
    return (ranges, clipLengths)
  }

  private static func outputLength(_ frames: Int) -> Int {
    (frames - 1) / convolutionStride + 1
  }

  static func placeholderCount(forFrames frames: Int) -> Int {
    let complete = frames / framesPerChunk * outputLength(framesPerChunk)
    let remaining = frames % framesPerChunk
    return complete + (remaining == 0 ? 0 : outputLength(remaining))
  }

  private func positionEmbedding(count: Int) -> MLXArray {
    let pair = 2
    let base: Float = 10_000
    let half = configuration.dModel / pair
    let factor = -log(base) / Float(half - 1)
    let frequency = exp(MLXArray(0..<half).asType(.float32) * factor)
    let position = MLXArray(0..<count).asType(.float32).expandedDimensions(axis: 1)
    let angles = position * frequency
    return concatenated([sin(angles), cos(angles)], axis: -1)
  }
}

// MARK: - Qwen3OmniAudioLayer

private final class Qwen3OmniAudioLayer: Module {
  @ModuleInfo(key: "self_attn") private var attention: Qwen3OmniAudioAttention
  @ModuleInfo(key: "self_attn_layer_norm") private var attentionNorm: LayerNorm
  @ModuleInfo(key: "final_layer_norm") private var finalNorm: LayerNorm
  private let fc1: Linear
  private let fc2: Linear

  init(_ configuration: Qwen3OmniAudioConfiguration) {
    let width = configuration.dModel
    _attention.wrappedValue = Qwen3OmniAudioAttention(
      width: width,
      heads: configuration.encoderAttentionHeads
    )
    _attentionNorm.wrappedValue = LayerNorm(dimensions: width)
    _finalNorm.wrappedValue = LayerNorm(dimensions: width)
    fc1 = Linear(width, configuration.encoderFFNDim)
    fc2 = Linear(configuration.encoderFFNDim, width)
  }

  func callAsFunction(_ input: MLXArray, windows: [Int]) -> MLXArray {
    let hidden = input + attention(attentionNorm(input), windows: windows)
    return hidden + fc2(gelu(fc1(finalNorm(hidden))))
  }
}

// MARK: - Qwen3OmniAudioAttention

private final class Qwen3OmniAudioAttention: Module {
  private let heads: Int
  private let headWidth: Int
  @ModuleInfo(key: "q_proj") private var query: Linear
  @ModuleInfo(key: "k_proj") private var key: Linear
  @ModuleInfo(key: "v_proj") private var value: Linear
  @ModuleInfo(key: "out_proj") private var output: Linear

  init(width: Int, heads: Int) {
    self.heads = heads
    headWidth = width / heads
    _query.wrappedValue = Linear(width, width)
    _key.wrappedValue = Linear(width, width)
    _value.wrappedValue = Linear(width, width)
    _output.wrappedValue = Linear(width, width)
  }

  func callAsFunction(_ input: MLXArray, windows: [Int]) -> MLXArray {
    let sequenceAxis = 2
    let widthAxis = 3
    let length = input.dim(0)
    func projected(_ layer: Linear) -> MLXArray {
      layer(input).reshaped(1, length, heads, headWidth).transposed(0, sequenceAxis, 1, widthAxis)
    }
    let queries = projected(query)
    let keys = projected(key)
    let values = projected(value)
    let scale = 1 / sqrt(Float(headWidth))
    var start = 0
    let contexts = windows.map { count in
      let range = start..<(start + count)
      start += count
      return MLXFast.scaledDotProductAttention(
        queries: queries[0..., 0..., range, 0...],
        keys: keys[0..., 0..., range, 0...],
        values: values[0..., 0..., range, 0...],
        scale: scale,
        mask: .none
      )
    }
    let context = concatenated(contexts, axis: sequenceAxis).transposed(
      0,
      sequenceAxis,
      1,
      widthAxis
    )
    return output(context.reshaped(length, heads * headWidth))
  }
}
