//
//  LFM3OmniAudioInput.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXDecisions
import MLXLLM
import MLXLMCommon
import MLXNN

// The audio encoder uses the dimensions from this [D1 Omni checkpoint](https://huggingface.co/LiquidAI/d1-Omni-2B/tree/a0b7ef8eb06a45718a171cf08ac774a5d34432b8).
struct LFM3OmniAudioInputConfiguration: Decodable {
  struct Encoder: Decodable {
    let modelType: String
    let convChannels: Int
    let hiddenSize: Int
    let numMelBins: Int
    let slidingWindow: Int
    let textConfig: LFM2Configuration

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case convChannels = "conv_channels"
      case hiddenSize = "hidden_size"
      case numMelBins = "num_mel_bins"
      case slidingWindow = "sliding_window"
      case textConfig = "text_config"
    }
  }

  struct Text: Decodable {
    let modelType: String
    let hiddenSize: Int
    let vocabularySize: Int

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case hiddenSize = "hidden_size"
      case vocabularySize = "vocab_size"
    }
  }

  let modelType: String
  let audioEncoder: Encoder
  let audioTokenID: Int
  let text: Text

  enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case audioEncoder = "audio_encoder_config"
    case audioTokenID = "audio_token_id"
    case text = "text_config"
  }
}

// MARK: - LFM3OmniAudioDownsampler

private final class LFM3OmniAudioDownsampler: Module {
  @ModuleInfo(key: "conv_in") var convIn: Conv2d
  @ModuleInfo(key: "conv_mid") var convMid: Conv2d
  @ModuleInfo(key: "lin_mid") var linearMid: Conv2d
  @ModuleInfo(key: "conv_end") var convEnd: Conv2d
  @ModuleInfo(key: "lin_end") var linearEnd: Conv2d
  @ModuleInfo(key: "lin_out") var linearOut: Conv1d

  init(channels: Int, flattenedWidth: Int, width: Int) {
    let kernel: IntOrPair = 3
    let step: IntOrPair = 2
    _convIn.wrappedValue = Conv2d(
      inputChannels: 1,
      outputChannels: channels,
      kernelSize: kernel,
      stride: step,
      padding: 1)
    _convMid.wrappedValue = Conv2d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: kernel,
      stride: step,
      padding: 1,
      groups: channels)
    _linearMid.wrappedValue = Conv2d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: 1)
    _convEnd.wrappedValue = Conv2d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: kernel,
      stride: step,
      padding: 1,
      groups: channels)
    _linearEnd.wrappedValue = Conv2d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: 1)
    _linearOut.wrappedValue = Conv1d(
      inputChannels: flattenedWidth, outputChannels: width, kernelSize: 1)
  }

  func callAsFunction(_ features: MLXArray) -> MLXArray {
    let input = features.asType(convIn.weight.dtype).reshaped(
      1, features.dim(0), features.dim(1), 1)
    let first = silu(convIn(input))
    let second = silu(linearMid(convMid(first)))
    let third = silu(linearEnd(convEnd(second)))
    // Torch flattens channels before mel bins in its channels-first tensor.
    let timeAxis = 2
    let channelAxis = 3
    let flattened = third.transposed(0, timeAxis, channelAxis, 1).reshaped(
      1, third.dim(timeAxis), -1)
    return linearOut(flattened)
  }
}

// MARK: - LFM3OmniAudioEncoder

private final class LFM3OmniAudioEncoder: Module {
  @ModuleInfo var downsample: LFM3OmniAudioDownsampler
  @ModuleInfo var lfm: LFM2EmbeddedEncoder
  private let slidingWindow: Int

  init(_ config: LFM3OmniAudioInputConfiguration.Encoder, flattenedWidth: Int) throws {
    _downsample.wrappedValue = LFM3OmniAudioDownsampler(
      channels: config.convChannels, flattenedWidth: flattenedWidth, width: config.hiddenSize)
    _lfm.wrappedValue = try LFM2EmbeddedEncoder(config.textConfig, width: config.hiddenSize)
    slidingWindow = config.slidingWindow
  }

  func callAsFunction(
    _ features: MLXArray,
    budget: Int
  ) throws -> MLXArray {
    let input = downsample(features)
    let mask = D1SetAttention(
      groups: MLXArray.zeros([input.dim(1)], dtype: .int32),
      window: slidingWindow,
      budget: budget)
    return try lfm(input, attention: mask)
  }
}

// MARK: - LFM3OmniAudioProjector

private final class LFM3OmniAudioProjector: Module {
  @ModuleInfo(key: "layer_norm") var norm: LayerNorm
  @ModuleInfo(key: "linear_1") var first: Linear
  @ModuleInfo(key: "linear_2") var second: Linear

  init(inputWidth: Int, outputWidth: Int) {
    let epsilon: Float = 1e-5
    _norm.wrappedValue = LayerNorm(dimensions: inputWidth, eps: epsilon)
    _first.wrappedValue = Linear(inputWidth, outputWidth)
    _second.wrappedValue = Linear(outputWidth, outputWidth)
  }

  func callAsFunction(_ encoded: MLXArray) -> MLXArray {
    second(gelu(first(norm(encoded))))
  }
}

// MARK: - LFM3OmniAudioInput

/// D1 Omni replaces the prompt's audio markers with the encoded clip before scoring.
final class LFM3OmniAudioInput: Module {
  static let featureStride = 8
  private let config: LFM3OmniAudioInputConfiguration
  @ModuleInfo(key: "audio_encoder") private var encoder: LFM3OmniAudioEncoder
  @ModuleInfo(key: "audio_projector") private var projector: LFM3OmniAudioProjector

  init(configuration: Data) throws {
    let parsed = try JSONDecoder().decode(
      LFM3OmniAudioInputConfiguration.self, from: configuration)
    let flattenedWidth = try Self.flattenedWidth(configuration: parsed)
    self.config = parsed
    _encoder.wrappedValue = try LFM3OmniAudioEncoder(
      parsed.audioEncoder, flattenedWidth: flattenedWidth)
    _projector.wrappedValue = LFM3OmniAudioProjector(
      inputWidth: parsed.audioEncoder.hiddenSize, outputWidth: parsed.text.hiddenSize)
  }

  static func flattenedWidth(configuration config: LFM3OmniAudioInputConfiguration) throws -> Int {
    let settings = config.audioEncoder
    let stride = Self.featureStride
    let (flattenedWidth, overflow) = (settings.numMelBins / stride)
      .multipliedReportingOverflow(by: settings.convChannels)
    guard config.modelType == "lfm3_omni", config.text.modelType == "lfm3",
      config.text.hiddenSize > 0, config.text.vocabularySize > 0,
      (0..<config.text.vocabularySize).contains(config.audioTokenID),
      settings.modelType == "lfm3_omni_encoder", settings.numMelBins > 0,
      settings.numMelBins.isMultiple(of: stride), settings.convChannels > 0,
      settings.hiddenSize > 0, settings.slidingWindow > 0, !overflow
    else { throw DecisionError.unsupportedModel("Check the LFM3-Omni audio configuration.") }
    return flattenedWidth
  }

  static func audioPositions(forFrames frames: Int) -> Int {
    1 + (frames - 1) / featureStride
  }

  func processor(configuration: Data) throws -> LFM3OmniAudioProcessor {
    try LFM3OmniAudioProcessor(checkpoint: config, processor: configuration)
  }

  func inserting(
    _ clip: LFM3OmniPreparedAudio,
    into embeddings: MLXArray,
    tokens: [Int],
    groups: [Int],
    budget: Int
  ) throws -> MLXArray {
    guard let first = tokens.firstIndex(of: config.audioTokenID), first > 0,
      groups.count == tokens.count, clip.tokenIDs.count <= tokens.count - first + 1
    else {
      throw DecisionError.invalidAudio("Include the expanded audio span in the shared state.")
    }
    let start = first - 1
    let span = start..<start + clip.tokenIDs.count
    guard tokens[span].elementsEqual(clip.tokenIDs), groups[span].allSatisfy({ $0 < 0 }) else {
      throw DecisionError.invalidAudio("Match the complete audio span to the shared state.")
    }
    return try inserting(
      clip.features,
      into: embeddings,
      tokens: tokens,
      groups: groups,
      budget: budget)
  }

  /// The published checkpoint uses Torch layouts for all convolution weights.
  func checkpointTensors(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
    let prefixes = ["model.audio_encoder.", "model.audio_projector."]
    let matrixConvolutionRank = 4
    let vectorConvolutionRank = 3
    let widthAxis = 2
    let heightAxis = 3
    let convolution = Set(
      ["conv_in", "conv_mid", "lin_mid", "conv_end", "lin_end"]
        .map { "audio_encoder.downsample.\($0).weight" })
    var converted = [String: MLXArray]()
    for (key, value) in weights where prefixes.contains(where: key.hasPrefix) {
      let name = String(key.dropFirst("model.".count))
      let weight: MLXArray
      if convolution.contains(name), value.ndim == matrixConvolutionRank {
        weight = value.transposed(0, widthAxis, heightAxis, 1)
      } else if name == "audio_encoder.downsample.lin_out.weight"
        || name.hasSuffix(".conv.conv.weight"), value.ndim == vectorConvolutionRank
      {
        weight = value.transposed(0, widthAxis, 1)
      } else {
        weight = value
      }
      converted[name] = weight
    }
    let expected = parameters().flattened()
    guard Set(converted.keys) == Set(expected.map(\.0)),
      expected.allSatisfy({ name, target in
        guard let tensor = converted[name] else { return false }
        return tensor.shape == target.shape
          && [.float32, .float16, .bfloat16].contains(tensor.dtype)
      })
    else {
      throw DecisionError.unsupportedModel(
        "Match the LFM3-Omni audio tensor keys and dimensions.")
    }
    return converted
  }

  func inserting(
    _ features: MLXArray,
    into embeddings: MLXArray,
    tokens: [Int],
    groups: [Int],
    budget: Int
  ) throws -> MLXArray {
    try Task.checkCancellation()
    let rank = 2
    guard features.ndim == rank, features.dim(0) == config.audioEncoder.numMelBins,
      features.dim(1) > 0, features.dtype.isFloatingPoint
    else { throw DecisionError.invalidAudio("Provide nonempty LFM3-Omni log-mel features.") }
    let count = Self.audioPositions(forFrames: features.dim(1))
    let positions = tokens.indices.filter { tokens[$0] == config.audioTokenID }
    guard budget > 0, embeddings.shape == [1, tokens.count, config.text.hiddenSize],
      groups.count == tokens.count, positions.count == count,
      positions.allSatisfy({ groups[$0] < 0 })
    else {
      throw DecisionError.invalidAudio(
        "Match LFM3-Omni audio features to reserved state tokens.")
    }
    guard all(isFinite(features)).item(Bool.self) else {
      throw DecisionError.invalidAudio("Provide finite LFM3-Omni log-mel features.")
    }
    let projected = try projector(
      encoder(
        features,
        budget: budget))[0]
    guard projected.shape == [count, config.text.hiddenSize] else {
      throw DecisionError.invalidAudio(
        "The LFM3-Omni audio projector returned an unexpected shape.")
    }
    let replaced = embeddings.reshaped(embeddings.shape)
    replaced[0, MLXArray(positions), 0...] = projected.asType(embeddings.dtype)
    try Task.checkCancellation()
    return replaced
  }
}
