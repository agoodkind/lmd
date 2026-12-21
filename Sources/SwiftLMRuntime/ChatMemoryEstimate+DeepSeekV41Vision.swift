//
//  ChatMemoryEstimate+DeepSeekV41Vision.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import SwiftLMCore

private let log = AppLogger.logger(category: "DeepSeekV41VisionMemory")

extension ChatMemoryEstimate {
  static func estimateDeepSeekV41Vision(
    model: ModelDescriptor, config: ModelLoadConfig, metadata: Data
  ) throws -> Self {
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let media = try DeepSeekV41Vision(metadata: metadata, directory: directory)
    try ModelCatalog.validateDeepSeekV41ImageMarker(media.admission, in: directory)
    let storage = try deepSeekStorage(directory, v41Metadata: metadata)
    let target = try DeepSeekV41(metadata, floatWeights: storage.floatWeights)
    let sizes = storage.sizes + media.sizes
    let payload = try sizes.reduce(0) { try sum($0, $1) }
    let padding = try allocatorPadding(sizes, pageSize: Int64(getpagesize()))
    log.debug("memory.deepseek_v41_vision bytes=\(payload, privacy: .public)")
    return try estimateIndexedText(
      target,
      modelBytes: payload,
      context: config.contextLength,
      options: config.chat,
      padding: padding,
      media: media)
  }

  struct DeepSeekV41Vision: IndexedMedia {
    let admission: DeepseekV41VisionAdmission
    let sizes: [Int64]

    init(metadata: Data, directory: URL) throws {
      admission = try DeepseekV41VisionAdmission(configuration: metadata)
      var expected = admission.tensorShapes
      var visual = [Int64]()
      func validate(name: String, dtype: String?, shape: [Int]?, bytes: Int64) throws {
        guard let key = DeepseekV41VisionAdmission.visualTensorName(name) else { return }
        guard let dtype, ["BF16", "F16", "F32"].contains(dtype),
          let shape, expected.removeValue(forKey: key) == shape
        else { throw EstimationError.invalid("Check the DeepSeek V4.1 vision tensor \(name).") }
        let width = dtype == "F32" ? Limits.floatBytes : Limits.halfBytes
        let required = try shape.reduce(width) { try product($0, Int64($1)) }
        guard required == bytes else {
          throw EstimationError.invalid("Incorrect DeepSeek V4.1 tensor length for \(name).")
        }
        visual.append(bytes)
      }
      let tensors = try safetensorSizes(in: directory, validate: validate)
      guard expected.isEmpty, !visual.isEmpty,
        tensors["language_model.embed.weight"] != nil || tensors["embed.weight"] != nil,
        tensors["language_model.head.weight"] != nil || tensors["head.weight"] != nil
      else {
        throw EstimationError.invalid("Provide the complete DeepSeek V4.1 text and vision weights.")
      }
      sizes = visual
    }

    private func patchCount(_ tokens: Int64) throws -> Int64 {
      try product(tokens, Int64(admission.spatialMerge), Int64(admission.spatialMerge))
    }

    func pixelBytes(tokens: Int64) throws -> Int64 {
      try product(patchCount(tokens), Int64(admission.patchWidth), Limits.floatBytes)
    }

    func workspace(tokens: Int64, video: Bool) throws -> Int64 {
      guard !video else { throw EstimationError.invalid("DeepSeek V4.1 does not accept video.") }
      let largestImage = min(tokens, Int64(admission.maximumImageTokens))
      let patches = try patchCount(largestImage)
      let vision = Int64(admission.visionWidth)
      let text = Int64(admission.textWidth)
      let projectionBuffers: Int64 = 8
      let projections = try product(patches, vision, projectionBuffers, Limits.floatBytes)
      let mlpBuffers: Int64 = 4
      let mlp = try product(
        patches, Int64(admission.intermediateWidth), mlpBuffers, Limits.floatBytes)
      let attentionBuffers: Int64 = 2
      let attention = try product(
        patches, patches, Int64(admission.attentionHeads), attentionBuffers, Limits.floatBytes)
      let aligned = try product(largestImage, Int64(admission.mergeWidth), Limits.floatBytes)
      let embeddingBuffers: Int64 = 3
      let embeddings = try product(tokens, text, embeddingBuffers, Limits.floatBytes)
      return try sum(
        pixelBytes(tokens: tokens), projections, max(mlp, attention), aligned, embeddings)
    }
  }
}
