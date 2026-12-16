//
//  ChatMemoryEstimate+MiniMaxVision.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXVLM
import SwiftLMCore

extension ChatMemoryEstimate {
  static func defaultMiniMaxVideo(_ model: ModelDescriptor) throws -> Self? {
    guard model.capabilities.video, !model.path.lowercased().hasSuffix(".gguf") else { return nil }
    let path = URL(fileURLWithPath: model.path).appendingPathComponent("config.json")
    guard FileManager.default.isReadableFile(atPath: path.path) else { return nil }
    let data = try Data(contentsOf: path)
    guard convertedText(data) == .miniMaxVL else { return nil }
    return try estimateMiniMaxVision(model: model, config: .default, metadata: data, video: true)
  }

  static func estimateMiniMaxVision(
    model: ModelDescriptor, config: ModelLoadConfig, metadata: Data, video: Bool
  ) throws -> Self {
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let media = try MiniMaxVision(metadata: metadata, directory: directory)
    let target = try MiniMaxM3(metadata, floatWeights: media.floatText)
    let payload = try media.sizes.reduce(0) { try sum($0, $1) }
    let extra = try allocatorPadding(media.sizes, pageSize: Int64(getpagesize()))
    return try estimateIndexedText(
      target,
      modelBytes: payload,
      context: config.contextLength,
      options: config.chat,
      padding: extra,
      media: media,
      video: video
    )
  }

  struct MiniMaxVision {
    private struct Video: Decodable { let fps: Double? }
    private struct Rate: Decodable { let videoProcessor: Video }

    let config: MiniMaxM3VLConfiguration
    let processor: MiniMaxM3VLProcessorConfiguration
    let frameRate: Double
    let sizes: [Int64]
    let floatText: Bool

    var markers: [String: Int] {
      ["]<]image[>[": config.imageTokenIndex, "]<]video[>[": config.videoTokenIndex]
    }

    init(metadata: Data, directory: URL) throws {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      guard try !decoder.decode(MiniMaxMode.self, from: metadata).languageModelOnly else {
        throw EstimationError.invalid("This MiniMax M3 checkpoint requires text mode.")
      }
      let data = try MiniMaxM3VLProcessorConfiguration.resolve(directory: directory)
      try MiniMaxM3VL.validate(configuration: metadata, processor: data)
      frameRate = try decoder.decode(Rate.self, from: data).videoProcessor.fps ?? 1
      config = try JSONDecoder().decode(MiniMaxM3VLConfiguration.self, from: metadata)
      processor = try JSONDecoder().decode(MiniMaxM3VLProcessorConfiguration.self, from: data)
      var expected = try Self.shapes(config)
      var wide = false
      func validate(name: String, dtype: String?, shape: [Int]?, bytes: Int64) throws {
        if MiniMaxM3.usesWeight(name) {
          if dtype == "F32", !name.hasSuffix(".e_score_correction_bias") { wide = true }
          return
        }
        guard let dtype, ["BF16", "F16", "F32"].contains(dtype), let shape,
          let dimensions = expected.removeValue(forKey: name), shape == dimensions
        else { throw EstimationError.invalid("Check the MiniMax M3 tensor \(name).") }
        let width = dtype == "F32" ? Limits.floatBytes : Limits.halfBytes
        let required = try shape.reduce(width) { try product($0, Int64($1)) }
        guard required == bytes else {
          throw EstimationError.invalid("Incorrect MiniMax M3 tensor length for \(name).")
        }
      }
      let tensors = try safetensorSizes(in: directory, validate: validate)
      guard expected.isEmpty,
        tensors["language_model.model.embed_tokens.weight"] != nil
          || tensors["model.embed_tokens.weight"] != nil,
        tensors["language_model.lm_head.weight"] != nil || tensors["lm_head.weight"] != nil
      else {
        throw EstimationError.invalid("Provide the complete MiniMax M3 vision and text checkpoint.")
      }
      sizes = Array(tensors.values)
      floatText = wide
    }

    private static func shapes(_ config: MiniMaxM3VLConfiguration) throws -> [String: [Int]] {
      let vision = config.vision
      let maximumLayers = 1_024
      guard vision.depth <= maximumLayers else {
        throw EstimationError.invalid("Check the MiniMax M3 vision depth.")
      }
      let width = vision.hiddenSize
      let text = config.text.hiddenSize
      let patch = vision.patchSize
      let root = "vision_tower.vision_model."
      let channels = 3
      var result = [
        root + "embeddings.patch_embedding.weight": [
          width, channels, config.temporalPatchSize, patch, patch,
        ]
      ]
      func layer(_ path: String, output: Int, input: Int? = nil) {
        result[path + ".weight"] = input.map { [output, $0] } ?? [output]
        result[path + ".bias"] = [output]
      }
      layer(root + "pre_layrnorm", output: width)
      for index in 0..<vision.depth {
        let path = root + "encoder.layers.\(index)."
        layer(path + "layer_norm1", output: width)
        layer(path + "layer_norm2", output: width)
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
          layer(path + "self_attn." + name, output: width, input: width)
        }
        layer(path + "mlp.fc1", output: vision.intermediateSize, input: width)
        layer(path + "mlp.fc2", output: width, input: vision.intermediateSize)
      }
      layer("multi_modal_projector.linear_1", output: config.projectorHiddenSize, input: width)
      layer("multi_modal_projector.linear_2", output: text, input: config.projectorHiddenSize)
      let merged = config.mergeSize * config.mergeSize * text
      layer("patch_merge_mlp.linear_1", output: text, input: merged)
      layer("patch_merge_mlp.linear_2", output: text, input: text)
      return result
    }

    func pixelBytes(tokens: Int64) throws -> Int64 {
      let patch = Int64(config.vision.patchSize)
      let merge = Int64(config.mergeSize)
      let channels: Int64 = 3
      let temporal = Int64(config.temporalPatchSize)
      let samples = try product(tokens, merge, merge, channels, temporal, patch, patch)
      return try product(samples, Limits.floatBytes)
    }

    func workspace(tokens: Int64, video: Bool) throws -> Int64 {
      let vision = config.vision
      let media = video ? processor.video : processor.image
      let patch = Int64(vision.patchSize)
      let merge = Int64(config.mergeSize)
      let group = try product(merge, merge)
      let rows = try product(tokens, group)
      let frame = max(group, Int64(media.maxPixels) / (try product(patch, patch)))
      let frames = video ? Int64(vision.maxFrames) : 1
      // The tower evaluates each segment independently. Pixel tensors for the whole request
      // can overlap the normalized frames and the concatenated patch array.
      let segment = try min(rows, product(frame, frames))
      let pixels = try pixelBytes(tokens: tokens)
      let merged = try product(tokens, Int64(config.text.hiddenSize), Limits.floatBytes)
      let inputs = try product(pixels, Limits.pair)
      let width = Int64(vision.hiddenSize)
      let heads = Int64(vision.numHeads)
      let head = width / heads
      let projections: Int64 = 3
      let rotary = try product(segment, head, Limits.floatBytes, Limits.pair)
      let qkv = try product(segment, width, projections, Limits.floatBytes)
      let scores =
        try Limits.FusedHeadWidth(rawValue: head) == nil
        ? product(heads, segment, segment, projections, Limits.floatBytes) : 0
      let mlp = try product(segment, Int64(vision.intermediateSize), Limits.pair, Limits.floatBytes)
      let residual = try product(segment, width, Limits.pair, Limits.floatBytes)
      let encoder = try sum(rotary, residual, max(sum(qkv, scores), mlp))
      let mapped = try product(segment, Int64(config.text.hiddenSize), Limits.floatBytes)
      let hidden = try product(segment, Int64(config.projectorHiddenSize), Limits.floatBytes)
      let projector = try sum(
        residual, mapped, product(hidden, Limits.pair), product(mapped / group, projections))
      let embedding = try product(merged, projections)
      return try sum(inputs, embedding, max(encoder, projector))
    }
  }
}

// MARK: - MiniMaxMode

private struct MiniMaxMode: Decodable {
  let languageModelOnly: Bool

  init(from decoder: Decoder) throws {
    enum Key: CodingKey { case languageModelOnly }
    let fields = try decoder.container(keyedBy: Key.self)
    languageModelOnly = try fields.decodeIfPresent(Bool.self, forKey: .languageModelOnly) ?? false
  }
}
