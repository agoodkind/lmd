//
//  ChatMemoryEstimate+GLMVision.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "GLM5NextVisionMemory")

extension ChatMemoryEstimate {
  static func estimateGLMVision(
    model: ModelDescriptor, config: ModelLoadConfig, metadata: Data, video: Bool
  ) throws -> Self {
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let media = try GLMVision(metadata: metadata, directory: directory)
    let target = try GLM5Next(metadata, floatWeights: media.floatText)
    let payload = try media.sizes.reduce(0) { try sum($0, $1) }
    let extra = try allocatorPadding(media.sizes, pageSize: Int64(getpagesize()))
    return try estimateIndexedText(
      target,
      modelBytes: payload,
      context: config.contextLength,
      options: config.chat,
      padding: extra,
      media: media,
      video: video)
  }

  struct GLMVision: IndexedMedia {
    let config: GLM5NextVisionConfiguration
    let sizes: [Int64]
    let floatText: Bool
    let videoSettings: GLM5NextVideoConfiguration?
    private let imageLimit: Int

    init(metadata: Data, directory: URL) throws {
      let file = directory.appendingPathComponent("preprocessor_config.json")
      let processor = try Data(contentsOf: file)
      try GLM5NextVision.validate(configuration: metadata, processor: processor)
      imageLimit = try JSONDecoder().decode(
        GLM5NextImageConfiguration.self, from: processor
      ).maxImageTokens
      config = try JSONDecoder().decode(GLM5NextVisionConfiguration.self, from: metadata)
      videoSettings = Self.videoProcessor(
        metadata: metadata, processor: processor, directory: directory)
      var shapes = config.tensorShapes
      var media = [Int64]()
      var embedding = false
      var output = false
      let storage = try glmStorage(in: directory, metadata: metadata) { name, dtype, shape, size in
        guard let canonical = Self.visualName(name) else {
          if name.hasSuffix(".embed_tokens.weight") { embedding = true }
          if name == "lm_head.weight" || name == "language_model.lm_head.weight" { output = true }
          return
        }
        guard let dtype, let shape, let expected = shapes.removeValue(forKey: canonical),
          try Self.compatible(canonical, expected: expected, shape: shape, dtype: dtype, size: size)
        else { throw EstimationError.invalid("Check the GLM-5 Next vision tensor \(name).") }
        media.append(size)
      }
      guard shapes.isEmpty, embedding, output else {
        throw EstimationError.invalid("Supply the complete GLM-5 Next text and vision checkpoint.")
      }
      sizes = storage.sizes + media
      floatText = storage.floatWeights
    }

    private static func visualName(_ key: String) -> String? {
      let namespaces = ["model.visual.", "visual.", "vision_tower.", "vision_model."]
      guard let prefix = namespaces.first(where: { key.hasPrefix($0) }) else { return nil }
      return "model.visual." + key.dropFirst(prefix.count)
    }

    private static func compatible(
      _ name: String, expected: [Int], shape: [Int], dtype: String, size: Int64
    ) throws -> Bool {
      guard ["BF16", "F16", "F32"].contains(dtype) else { return false }
      if shape != expected {
        // MLX stores convolution channels last. Converted PyTorch weights store them second.
        guard
          name == "model.visual.patch_embed.proj.weight"
            || name == "model.visual.downsample.weight"
        else { return false }
        let prefix = 2
        let native = [expected[0]] + Array(expected.dropFirst(prefix)) + [expected[1]]
        guard shape == native else { return false }
      }
      let width = dtype == "F32" ? Limits.floatBytes : Limits.halfBytes
      return try expected.reduce(width) { try product($0, Int64($1)) } == size
    }

    private static func videoProcessor(metadata: Data, processor: Data, directory: URL)
      -> GLM5NextVideoConfiguration?
    {
      let file = directory.appendingPathComponent("video_preprocessor_config.json")
      guard FileManager.default.fileExists(atPath: file.path) else { return nil }
      do {
        let data = try Data(contentsOf: file)
        try GLM5NextVision.validateVideo(configuration: metadata, processor: processor, video: data)
        return try JSONDecoder().decode(GLM5NextVideoConfiguration.self, from: data)
      } catch {
        log.info("glm.video_unavailable error=\(error.localizedDescription, privacy: .public)")
        return nil
      }
    }

    func pixelBytes(tokens: Int64) throws -> Int64 {
      let vision = config.vision
      let merge = Int64(vision.spatialMergeSize)
      let patch = Int64(vision.patchSize)
      return try product(
        tokens,
        merge,
        merge,
        patch,
        patch,
        Int64(vision.inChannels),
        Int64(vision.temporalPatchSize),
        Limits.floatBytes)
    }

    func workspace(tokens: Int64, video: Bool) throws -> Int64 {
      let perImage: Int
      if video {
        guard let videoSettings else {
          throw EstimationError.invalid("Provide the GLM-5 Next video processor settings.")
        }
        perImage = videoSettings.maxImageTokens
      } else {
        perImage = imageLimit
      }
      let vision = config.vision
      let merge = Int64(vision.spatialMergeSize)
      let patches = try product(tokens, merge, merge)
      let width = Int64(vision.hiddenSize)
      let heads = Int64(vision.numHeads)
      let head = width / heads
      // The tower assembles all patch rows but attends to each image independently.
      let largest = try product(min(tokens, Int64(perImage)), merge, merge)
      let matrices: Int64 = 3
      let scores =
        try Limits.FusedHeadWidth(rawValue: head) == nil
        ? product(heads, largest, largest, matrices, Limits.floatBytes) : 0
      let rotary = try product(patches, head, Limits.pair, Limits.floatBytes)
      let qkv = try product(patches, width, matrices, Limits.floatBytes)
      let mlp = try product(patches, Int64(vision.intermediateSize), matrices, Limits.floatBytes)
      let residual = try product(patches, width, Limits.pair, Limits.floatBytes)
      let encoder = try sum(rotary, residual, max(sum(qkv, scores), mlp))
      // Downsampling merges adjacent patches before the gated projection into text space.
      let merged = try product(tokens, Int64(vision.outHiddenSize), Limits.floatBytes)
      let projected = try product(
        tokens, Int64(config.projectionIntermediateSize), matrices, Limits.floatBytes)
      let projector = try sum(residual, product(merged, Limits.pair), projected)
      let pixels = try product(pixelBytes(tokens: tokens), Limits.pair)
      let embeddings = try product(merged, matrices)
      return try sum(pixels, embeddings, max(encoder, projector))
    }
  }
}
