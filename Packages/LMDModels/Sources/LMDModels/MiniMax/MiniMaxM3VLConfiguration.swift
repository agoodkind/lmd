//
//  MiniMaxM3VLConfiguration.swift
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

private let rgbChannels = 3
private let rotaryAxes = 3
private let rotaryPair = 2
private let minimumHeadWidth = rotaryAxes * rotaryPair
private let featureAxis = 2

// MARK: - MiniMaxM3VLConfiguration

public struct MiniMaxM3VLConfiguration: Decodable, Sendable {
  struct Compression: Decodable, Sendable, Equatable {
    let method: String
    let spatial: Int
    let temporal: Int

    enum CodingKeys: String, CodingKey {
      case method = "image_token_compression_method"
      case spatial = "spatial_merge_size"
      case temporal = "temporal_patch_size"
    }
  }

  public struct Vision: Decodable, Sendable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHeads: Int
    public let depth: Int
    public let patchSize: Int
    public let maxFrames: Int
    let modelType: String
    let channels: Int
    let activation: String
    let positionType: String
    let ropeMode: String
    let theta: Float
    let epsilon: Float
    let projectionDim: Int
    let compression: Compression?

    enum CodingKeys: String, CodingKey {
      case hiddenSize = "hidden_size"
      case intermediateSize = "intermediate_size"
      case numHeads = "num_attention_heads"
      case depth = "num_hidden_layers"
      case patchSize = "patch_size"
      case maxFrames = "vision_segment_max_frames"
      case modelType = "model_type"
      case channels = "num_channels"
      case activation = "hidden_act"
      case positionType = "position_embedding_type"
      case ropeMode = "rope_mode"
      case theta = "rope_theta"
      case epsilon = "layer_norm_eps"
      case projectionDim = "projection_dim"
      case compression = "img_token_compression_config"
    }
  }

  public let text: MiniMaxM3Configuration
  public let vision: Vision
  public let imageTokenIndex: Int
  public let videoTokenIndex: Int
  public let mergeSize: Int
  public let temporalPatchSize: Int
  public let projectorHiddenSize: Int
  let patchWidth: Int

  enum CodingKeys: String, CodingKey {
    case vision = "vision_config"
    case image = "image_token_index"
    case video = "video_token_index"
    case compression = "img_token_compression_config"
    case projector = "projector_hidden_size"
    case bias = "multimodal_projector_bias"
    case mergeBias = "patch_merge_bias"
    case activation = "projector_hidden_act"
    case mode = "process_image_mode"
    case layer = "vision_feature_layer"
    case strategy = "vision_feature_select_strategy"
  }

  public init(from decoder: Decoder) throws {
    text = try MiniMaxM3Configuration(from: decoder)
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    vision = try fields.decode(Vision.self, forKey: .vision)
    imageTokenIndex = try fields.decode(Int.self, forKey: .image)
    videoTokenIndex = try fields.decode(Int.self, forKey: .video)
    projectorHiddenSize = try fields.decode(Int.self, forKey: .projector)
    let compression = try fields.decodeIfPresent(Compression.self, forKey: .compression)
    guard text.modelType == "minimax_m3_vl",
      let layout = compression ?? vision.compression,
      vision.compression == nil || vision.compression == layout,
      layout.method == "patch_merge", vision.modelType == "clip_vision_model",
      vision.channels == rgbChannels, vision.activation == "gelu",
      vision.positionType == "rope", vision.ropeMode == "3d",
      vision.theta.isFinite, vision.theta > 0, vision.epsilon.isFinite, vision.epsilon > 0,
      vision.projectionDim == text.hiddenSize,
      try fields.decode(Bool.self, forKey: .bias),
      try fields.decodeIfPresent(Bool.self, forKey: .mergeBias) ?? true,
      try fields.decode(String.self, forKey: .activation) == "gelu",
      try fields.decode(String.self, forKey: .mode) == "dynamic_res",
      try fields.decode(Int.self, forKey: .layer) == -1,
      try fields.decode(String.self, forKey: .strategy) == "full"
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Select a converted MiniMax M3 vision tower.")
    }
    mergeSize = layout.spatial
    temporalPatchSize = layout.temporal
    let dimensions = [
      vision.hiddenSize, vision.intermediateSize, vision.numHeads, vision.depth,
      vision.patchSize, vision.maxFrames, mergeSize, temporalPatchSize, projectorHiddenSize,
    ]
    let limit = Int(Int32.max)
    guard dimensions.allSatisfy({ $0 > 0 && $0 <= limit }),
      vision.hiddenSize.isMultiple(of: vision.numHeads),
      vision.hiddenSize / vision.numHeads >= minimumHeadWidth,
      vision.patchSize <= limit / vision.patchSize / rgbChannels / temporalPatchSize,
      mergeSize <= limit / mergeSize / text.hiddenSize,
      imageTokenIndex != videoTokenIndex,
      (0..<text.vocabularySize).contains(imageTokenIndex),
      (0..<text.vocabularySize).contains(videoTokenIndex)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check MiniMax M3 vision dimensions and token IDs.")
    }
    patchWidth = vision.patchSize * vision.patchSize * temporalPatchSize * rgbChannels
  }

  func patchCount(_ grid: THW) throws -> Int {
    guard grid.t > 0, grid.h > 0, grid.w > 0,
      grid.h.isMultiple(of: mergeSize), grid.w.isMultiple(of: mergeSize),
      grid.t <= Int(Int32.max) / grid.h / grid.w
    else { throw VLMError.processing("Invalid MiniMax M3 patch grid.") }
    return grid.product
  }
}

// MARK: - MiniMaxM3Rotary

struct MiniMaxM3Rotary {
  let cosine: MLXArray
  let sine: MLXArray
  let width: Int

  init(_ config: MiniMaxM3VLConfiguration, grid: THW) {
    let vision = config.vision
    let merge = config.mergeSize
    let axis = rotaryPair * ((vision.hiddenSize / vision.numHeads) / minimumHeadWidth)
    width = rotaryAxes * axis
    var coordinates = [Float]()
    coordinates.reserveCapacity(grid.product * rotaryAxes)
    // QwenVL.patchify emits each spatial merge group contiguously.
    for frame in 0..<grid.t {
      for row in stride(from: 0, to: grid.h, by: merge) {
        for column in stride(from: 0, to: grid.w, by: merge) {
          for y in 0..<merge {
            for x in 0..<merge {
              coordinates.append(Float(frame))
              coordinates.append(Float(row + y))
              coordinates.append(Float(column + x))
            }
          }
        }
      }
    }
    let inverse = MLXArray(
      (0..<axis / rotaryPair).map { pow(vision.theta, -Float(rotaryPair * $0) / Float(axis)) })
    let angles = (MLXArray(coordinates, [grid.product, rotaryAxes, 1]) * inverse)
      .reshaped(grid.product, 1, width / rotaryPair)
    let phases = concatenated([angles, angles], axis: -1)
    cosine = cos(phases)
    sine = sin(phases)
  }

  func apply(_ input: MLXArray) -> MLXArray {
    let x = input[.ellipsis, ..<width]
    let rotated = concatenated(
      [-x[.ellipsis, (width / rotaryPair)...], x[.ellipsis, ..<(width / rotaryPair)]], axis: -1)
    let result = (x * cosine + rotated * sine).asType(input.dtype)
    if width == input.dim(-1) { return result }
    return concatenated([result, input[.ellipsis, width...]], axis: -1)
  }
}

// MARK: - MiniMaxM3VisionAttention

final class MiniMaxM3VisionAttention: Module {
  @ModuleInfo(key: "q_proj") var query: Linear
  @ModuleInfo(key: "k_proj") var key: Linear
  @ModuleInfo(key: "v_proj") var value: Linear
  @ModuleInfo(key: "out_proj") var output: Linear
  let heads: Int
  let scale: Float

  init(_ config: MiniMaxM3VLConfiguration.Vision) {
    let width = config.hiddenSize
    heads = config.numHeads
    let half: Float = 0.5
    scale = pow(Float(width / heads), -half)
    _query.wrappedValue = Linear(width, width, bias: true)
    _key.wrappedValue = Linear(width, width, bias: true)
    _value.wrappedValue = Linear(width, width, bias: true)
    _output.wrappedValue = Linear(width, width, bias: true)
  }

  func callAsFunction(_ x: MLXArray, positions: MiniMaxM3Rotary) -> MLXArray {
    func split(_ linear: Linear, rotate: Bool) -> MLXArray {
      let projected = linear(x).reshaped(x.dim(0), heads, -1)
      let values = rotate ? positions.apply(projected) : projected
      return values.transposed(1, 0, featureAxis)[.newAxis]
    }
    let y = MLXFast.scaledDotProductAttention(
      queries: split(query, rotate: true),
      keys: split(key, rotate: true),
      values: split(value, rotate: false),
      scale: scale,
      mask: .none)
    return output(y[0].transposed(1, 0, featureAxis).reshaped(x.shape))
  }
}

// MARK: - MiniMaxM3VisionMLP

final class MiniMaxM3VisionMLP: Module, UnaryLayer {
  @ModuleInfo var fc1: Linear
  @ModuleInfo var fc2: Linear

  init(_ config: MiniMaxM3VLConfiguration.Vision) {
    _fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
    _fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(gelu(fc1(x))) }
}

// MARK: - MiniMaxM3VisionLayer

final class MiniMaxM3VisionLayer: Module {
  @ModuleInfo(key: "self_attn") var attention: MiniMaxM3VisionAttention
  @ModuleInfo var mlp: MiniMaxM3VisionMLP
  @ModuleInfo(key: "layer_norm1") var first: LayerNorm
  @ModuleInfo(key: "layer_norm2") var second: LayerNorm

  init(_ config: MiniMaxM3VLConfiguration.Vision) {
    _attention.wrappedValue = MiniMaxM3VisionAttention(config)
    _mlp.wrappedValue = MiniMaxM3VisionMLP(config)
    _first.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.epsilon)
    _second.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.epsilon)
  }

  func callAsFunction(_ x: MLXArray, positions: MiniMaxM3Rotary) -> MLXArray {
    let residual = x + attention(first(x), positions: positions)
    return residual + mlp(second(residual))
  }
}

// MARK: - MiniMaxM3VisionEncoder

final class MiniMaxM3VisionEncoder: Module {
  @ModuleInfo var layers: [MiniMaxM3VisionLayer]

  init(_ config: MiniMaxM3VLConfiguration.Vision) {
    _layers.wrappedValue = (0..<config.depth).map { _ in MiniMaxM3VisionLayer(config) }
  }
}

// MARK: - MiniMaxM3Patches

final class MiniMaxM3Patches: Module {
  @ParameterInfo var weight: MLXArray

  init(_ config: MiniMaxM3VLConfiguration) {
    let patch = config.vision.patchSize
    _weight.wrappedValue = .zeros([
      config.vision.hiddenSize, rgbChannels, config.temporalPatchSize, patch, patch,
    ])
  }
}

// MARK: - MiniMaxM3VisionEmbeddings

final class MiniMaxM3VisionEmbeddings: Module {
  @ModuleInfo(key: "patch_embedding") var patch: MiniMaxM3Patches

  init(_ config: MiniMaxM3VLConfiguration) {
    _patch.wrappedValue = MiniMaxM3Patches(config)
  }
}

// MARK: - MiniMaxM3VisionTransformer

final class MiniMaxM3VisionTransformer: Module {
  @ModuleInfo var embeddings: MiniMaxM3VisionEmbeddings
  @ModuleInfo(key: "pre_layrnorm") var norm: LayerNorm
  @ModuleInfo var encoder: MiniMaxM3VisionEncoder

  init(_ config: MiniMaxM3VLConfiguration) {
    _embeddings.wrappedValue = MiniMaxM3VisionEmbeddings(config)
    _norm.wrappedValue = LayerNorm(
      dimensions: config.vision.hiddenSize, eps: config.vision.epsilon)
    _encoder.wrappedValue = MiniMaxM3VisionEncoder(config.vision)
  }

  func callAsFunction(_ pixels: MLXArray, positions: MiniMaxM3Rotary) -> MLXArray {
    let weight = embeddings.patch.weight
    let matrix = weight.reshaped(weight.dim(0), -1)
    var x = norm(pixels.asType(weight.dtype).matmul(matrix.T))
    for layer in encoder.layers {
      x = layer(x, positions: positions)
    }
    return x
  }
}

// MARK: - MiniMaxM3VisionTower

final class MiniMaxM3VisionTower: Module {
  @ModuleInfo(key: "vision_model") var model: MiniMaxM3VisionTransformer

  init(_ config: MiniMaxM3VLConfiguration) {
    _model.wrappedValue = MiniMaxM3VisionTransformer(config)
  }
}

// MARK: - MiniMaxM3Projector

final class MiniMaxM3Projector: Module, UnaryLayer {
  @ModuleInfo(key: "linear_1") var first: Linear
  @ModuleInfo(key: "linear_2") var second: Linear

  init(_ input: Int, _ hidden: Int, _ output: Int) {
    _first.wrappedValue = Linear(input, hidden, bias: true)
    _second.wrappedValue = Linear(hidden, output, bias: true)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray { second(gelu(first(x))) }
}
