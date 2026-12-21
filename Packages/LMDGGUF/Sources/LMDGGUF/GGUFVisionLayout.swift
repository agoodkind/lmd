//
//  GGUFVisionLayout.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct GGUFVisionLayout: Sendable {
  public typealias Tensor = GGUFArchive.Tensor

  public let configuration: Data
  public let deepstackCount: Int
  public let processorConfiguration: Data
  public let parameters: [String: Tensor]
  public let firstPatch: Tensor
  public let secondPatch: Tensor
  public let kernelShape: [Int]

  public init(metadata: [String: GGUFHeader.Value], tensors: [String: Tensor], outputWidth: Int)
    throws
  {
    let vision = try Vision(metadata: metadata, outputWidth: outputWidth)
    let processor = try Processor(metadata: metadata, patchSize: vision.patchSize)
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    configuration = try encoder.encode(vision)
    deepstackCount = vision.deepstackVisualIndexes.count
    processorConfiguration = try encoder.encode(processor)

    (parameters, (firstPatch, secondPatch)) = try Self.bindWeights(
      vision: vision, tensors: tensors, outputWidth: outputWidth)
    kernelShape = [
      vision.hiddenSize, vision.temporalPatchSize, vision.patchSize, vision.patchSize,
      vision.inChannels,
    ]
  }

  private static func validate(_ tensor: Tensor, name: String, linear: Bool) throws -> Tensor {
    let matrixRank = 2
    switch tensor.storage {
    case .f32, .f16, .bf16: return tensor
    default:
      guard linear, tensor.shape.count == matrixRank,
        tensor.storage.block.elements > 1 || tensor.storage == .e4m3
      else {
        throw GGUFError(
          "Unsupported vision tensor precision \(tensor.storage) for \(name).")
      }
      return tensor
    }
  }

  private static func bindWeights(vision: Vision, tensors: [String: Tensor], outputWidth: Int)
    throws -> ([String: Tensor], (Tensor, Tensor))
  {
    var remaining = tensors
    var weights = [String: Tensor]()
    let matrixRank = 2
    let projectionCount = 3
    func take(_ name: String, _ shape: [Int], linear: Bool = false) throws -> Tensor {
      guard let tensor = remaining.removeValue(forKey: name) else {
        throw GGUFError("Missing vision tensor \(name).")
      }
      guard tensor.shape == shape else {
        throw GGUFError("Expected \(name) shape \(shape), found \(tensor.shape).")
      }
      return try validate(tensor, name: name, linear: linear)
    }
    func bind(_ name: String, _ path: String, _ shape: [Int]) throws {
      weights[path + ".weight"] = try take(
        name + ".weight", shape, linear: shape.count == matrixRank)
      weights[path + ".bias"] = try take(name + ".bias", [shape[0]])
    }

    let width = vision.hiddenSize
    let patch = vision.patchSize
    let plane = [width, vision.inChannels, patch, patch]
    let first = try take("v.patch_embd.weight", plane)
    let second = try take("v.patch_embd.weight.1", plane)
    guard first.storage == second.storage else {
      throw GGUFError("The two temporal patch weights must use the same precision.")
    }
    weights["patch_embed.proj.bias"] = try take("v.patch_embd.bias", [width])
    weights["pos_embed.weight"] = try take(
      "v.position_embd.weight", [vision.numPositionEmbeddings, width])

    for index in 0..<vision.depth {
      let source = "v.blk.\(index)."
      let target = "blocks.\(index)."
      try bind(source + "ln1", target + "norm1", [width])
      try bind(source + "ln2", target + "norm2", [width])
      try bind(source + "attn_qkv", target + "attn.qkv", [projectionCount * width, width])
      try bind(source + "attn_out", target + "attn.proj", [width, width])
      try bind(
        source + "ffn_up", target + "mlp.linear_fc1", [vision.intermediateSize, width])
      try bind(
        source + "ffn_down", target + "mlp.linear_fc2", [width, vision.intermediateSize])
    }

    let merged = width * vision.spatialMergeSize * vision.spatialMergeSize
    try bind("v.post_ln", "merger.norm", [width])
    try bind("mm.0", "merger.linear_fc1", [merged, merged])
    try bind("mm.2", "merger.linear_fc2", [outputWidth, merged])
    for (index, block) in vision.deepstackVisualIndexes.enumerated() {
      let source = "v.deepstack.\(block)."
      let target = "deepstack_merger_list.\(index)."
      try bind(source + "norm", target + "norm", [merged])
      try bind(source + "fc1", target + "linear_fc1", [merged, merged])
      try bind(source + "fc2", target + "linear_fc2", [outputWidth, merged])
    }
    if let unexpected = remaining.keys.min() {
      throw GGUFError("Unexpected vision tensor \(unexpected).")
    }
    return (weights, (first, second))
  }
}

// MARK: - GGUFVisionLayout

extension GGUFVisionLayout {
  private struct Vision: Encodable {
    let modelType = "qwen3_vl"
    let depth: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let outHiddenSize: Int
    let numHeads: Int
    let patchSize: Int
    let spatialMergeSize = 2
    let temporalPatchSize = 2
    let numPositionEmbeddings: Int
    let inChannels = 3
    let hiddenAct = "gelu_pytorch_tanh"
    let deepstackVisualIndexes: [Int]

    init(metadata: [String: GGUFHeader.Value], outputWidth: Int) throws {
      func integer(_ key: String) -> Int? {
        GGUFHeader.integer(key, in: metadata)
      }
      guard case .text("clip") = metadata["general.architecture"],
        case .text("mmproj") = metadata["general.type"],
        case .text("qwen3vl_merger") = metadata["clip.projector_type"],
        integer("clip.has_vision_encoder") == 1
      else { throw GGUFError("Expected a vision-only Qwen3-VL merger projector.") }
      for key in ["clip.has_audio_encoder", "clip.has_gen_audio_encoder", "clip.use_silu"]
      where metadata[key] != nil && integer(key) != 0 {
        throw GGUFError("Unsupported Qwen3-VL projector flag \(key).")
      }
      let expectedEpsilon: Float = 1e-6
      let headAlignment = 4
      guard integer("clip.use_gelu") == 1,
        case .float(let epsilon) = metadata["clip.vision.attention.layer_norm_epsilon"],
        epsilon == expectedEpsilon,
        integer("clip.vision.spatial_merge_size") == spatialMergeSize
      else {
        throw GGUFError("Expected GELU, layer norm epsilon 1e-6 and 2x2 spatial merging.")
      }

      func dimension(_ field: String) throws -> Int {
        let key = "clip.vision." + field
        guard let value = integer(key), value > 0, value <= Int32.max else {
          throw GGUFError("Missing or invalid \(key).")
        }
        return value
      }
      depth = try dimension("block_count")
      guard case .integers(let layers) = metadata["clip.vision.is_deepstack_layers"],
        layers.count == depth, layers.allSatisfy({ $0 == 0 || $0 == 1 })
      else { throw GGUFError("Expected one Boolean DeepStack flag per vision block.") }
      deepstackVisualIndexes = layers.indices.filter { layers[$0] == 1 }
      outHiddenSize = try dimension("projection_dim")
      guard outHiddenSize == outputWidth else {
        throw GGUFError(
          "Vision output width \(outHiddenSize) does not match text width \(outputWidth)."
        )
      }
      hiddenSize = try dimension("embedding_length")
      intermediateSize = try dimension("feed_forward_length")
      numHeads = try dimension("attention.head_count")
      guard hiddenSize.isMultiple(of: numHeads),
        (hiddenSize / numHeads).isMultiple(of: headAlignment)
      else {
        throw GGUFError("Each vision attention head needs a width divisible by four.")
      }
      patchSize = try dimension("patch_size")
      let imageSize = try dimension("image_size")
      let side = imageSize / patchSize
      guard imageSize.isMultiple(of: patchSize), side.isMultiple(of: spatialMergeSize),
        side * side <= Int32.max
      else {
        throw GGUFError("Invalid vision patch grid.")
      }
      numPositionEmbeddings = side * side
    }
  }

  private struct Processor: Encodable {
    let imageMean: [Float]
    let imageStd: [Float]
    let patchSize: Int
    let mergeSize = 2
    let temporalPatchSize = 2
    let minPixels: Int
    let maxPixels: Int
    let imageProcessorType = "Qwen2VLImageProcessorFast"

    init(metadata: [String: GGUFHeader.Value], patchSize: Int) throws {
      guard case .floats(let mean) = metadata["clip.vision.image_mean"],
        case .floats(let std) = metadata["clip.vision.image_std"],
        mean.allSatisfy(\.isFinite), std.allSatisfy({ $0.isFinite && $0 > 0 })
      else { throw GGUFError("Expected finite RGB means and positive standard deviations.") }
      imageMean = mean
      imageStd = std
      self.patchSize = patchSize
      // Match the native Qwen3.5 budget of 64 to 16,384 merged image tokens.
      let stride = patchSize * mergeSize
      let maximumStride = 32_768
      let minimumTokens = 64
      let maximumTokens = 16_384
      guard stride <= maximumStride else { throw GGUFError("Unsupported vision patch size.") }
      minPixels = minimumTokens * stride * stride
      maxPixels = maximumTokens * stride * stride
    }
  }
}
