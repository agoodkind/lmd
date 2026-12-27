//
//  ChatMemoryEstimate+Vision.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXLLM
import MLXLMCommon
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "VisionMemoryEstimate")

extension ChatMemoryEstimate {
  struct DFlashVision {
    let image: ImageWorkspace
    let tokens: Int64
    let step: Int64

    // The caller can retain the pixels during generation. The target keeps one rotary delta.
    var retained: Int64 {
      get throws { try sum(image.input, Int64(MemoryLayout<Int32>.stride)) }
    }

    func prefill(text: Int64, capture: Int64, projecting: Int64) throws -> Int64 {
      let axes: Int64 = 3
      let positions = try product(tokens, axes, Int64(MemoryLayout<Int32>.stride))
      // Joining the chunk features creates one extra buffer before the draft projection.
      let join = tokens > step ? capture : 0
      let target = try sum(image.merged, positions, max(text, join))
      let draft = try sum(capture, max(target, projecting))
      return try sum(retained, max(image.vision, draft))
    }
  }

  public static func estimateMLX(
    model: ModelDescriptor, config: ModelLoadConfig, metadata: Data, draftMetadata: Data?
  ) throws -> Self {
    guard model.sizeBytes >= 0 else { throw EstimationError.invalid("Check the model size.") }
    let selected = model.loaded(with: config.chat)
    if let estimate = try estimateSpecialVision(model: selected, config: config, metadata: metadata)
    {
      return estimate
    }
    let vision = try usesQwenVision(selected, metadata: metadata)
    var float32Weights = false
    var weightBytes = model.sizeBytes
    let padding: Int64?
    if vision {
      padding = try visionWeightPadding(model: model)
    } else if let family = convertedText(metadata) {
      let directory = URL(fileURLWithPath: model.path, isDirectory: true)
      let sizes: [Int64]
      switch family {
      case .glm, .glmText:
        let storage = try glmStorage(in: directory, metadata: metadata)
        sizes = storage.sizes
        float32Weights = storage.floatWeights
      case .kimiK3, .kimiK31:
        sizes = try Array(safetensorSizes(in: directory).values)
        float32Weights = true
      case .miMo:
        let (storage, _) = try MiMoV2Storage.inspect(
          directory: directory, configuration: metadata, streamExperts: false)
        float32Weights = storage.requiresFloat32
        sizes = storage.residentSizes
      case .miniMax, .miniMaxVL:
        let storage = try miniMaxStorage(in: directory)
        guard !storage.sizes.isEmpty else {
          throw EstimationError.invalid("Provide the converted \(family.rawValue) weight shards.")
        }
        sizes = storage.sizes
        float32Weights = storage.floatWeights
      case .deepSeek, .v41, .v41Text:
        let storage = try deepSeekStorage(
          directory, v41Metadata: family == .deepSeek ? nil : metadata)
        sizes = storage.sizes
        float32Weights = storage.floatWeights
      }
      let payload = try sizes.reduce(0) { try sum($0, $1) }
      if family.usesIndexedText { weightBytes = payload }
      let extra = try allocatorPadding(sizes, pageSize: Int64(getpagesize()))
      padding = max(0, try sum(payload, extra) - weightBytes)
    } else {
      padding = nil
    }
    return try estimate(
      metadata: metadata,
      modelBytes: weightBytes,
      contextLength: config.contextLength,
      gguf: nil,
      options: config.chat,
      draftBytes: config.draftBytes ?? 0,
      draftMetadata: draftMetadata,
      allocatorPaddingBytes: padding,
      vision: vision,
      float32Weights: float32Weights)
  }

  private static func estimateSpecialVision(
    model: ModelDescriptor, config: ModelLoadConfig, metadata: Data
  ) throws -> Self? {
    let family = try JSONDecoder().decode(VisionFamily.self, from: metadata).modelType
    if let family, InklingModelAdmission.modelTypes.contains(family) {
      return try estimateInkling(model: model, config: config, metadata: metadata)
    }
    if family == Qwen3OmniChatAdmission.modelType {
      guard model.capabilities.vision, model.capabilities.audio, (config.draftBytes ?? 0) == 0
      else {
        throw EstimationError.invalid("Use Qwen3 Omni with media enabled and without a draft.")
      }
      let omni = try Qwen3OmniAdmission.inspect(
        configuration: metadata, directory: URL(fileURLWithPath: model.path))
      return try estimateIndexedText(
        omni,
        modelBytes: omni.loadBytes,
        context: config.contextLength,
        options: config.chat,
        padding: nil,
        media: omni)
    }
    if try isUnlimitedOCR(metadata) {
      return try estimateUnlimitedOCR(model: model, config: config)
    }
    if isGLM45VisionMoE(metadata) {
      guard model.capabilities.vision else {
        throw EstimationError.invalid("GLM-4.5V requires a supported local image checkpoint.")
      }
      return try estimateGLM45VisionMoE(model: model, config: config, metadata: metadata)
    }
    if try isDeepseekOCR2(metadata) {
      return try estimateDeepseekOCR2(model: model, config: config, metadata: metadata)
    }
    guard model.capabilities.vision else { return nil }
    switch convertedText(metadata) {
    case .v41:
      return try estimateDeepSeekV41Vision(model: model, config: config, metadata: metadata)
    case .glm:
      return try estimateGLMVision(model: model, config: config, metadata: metadata, video: false)
    case .miniMaxVL:
      return try estimateMiniMaxVision(
        model: model, config: config, metadata: metadata, video: false)
    default:
      return nil
    }
  }

  private struct VisionFamily: Decodable {
    let modelType: String?

    enum CodingKeys: String, CodingKey { case modelType = "model_type" }
  }

  private static func miniMaxStorage(
    in directory: URL
  ) throws -> (sizes: [Int64], floatWeights: Bool) {
    var wide = false
    func observe(name: String, dtype: String?) {
      if dtype == "F32", MiniMaxM3.usesWeight(name), !name.hasSuffix(".e_score_correction_bias") {
        wide = true
      }
    }
    let tensors = try safetensorSizes(in: directory, observe: observe)
    let text = tensors.filter { MiniMaxM3.usesWeight($0.key) }
    return (Array(text.values), wide)
  }

  static let batchedVisionFamilies = ["qwen2_5_vl": "qwen2", "qwen3_vl": "qwen3"]

  public static func supportsExpertVision(_ model: ModelDescriptor) throws -> Bool {
    guard !model.path.lowercased().hasSuffix(".gguf"),
      try ModelCatalog.hasSafetensors(in: model.path)
    else { return false }
    let family = try JSONDecoder().decode(VisionFamily.self, from: configuration(model))
    return family.modelType == "qwen4_moe"
  }

  public static func supportsCompressedVision(_ model: ModelDescriptor) throws -> Bool {
    guard !model.path.lowercased().hasSuffix(".gguf") else { return false }
    let family = try JSONDecoder().decode(VisionFamily.self, from: configuration(model))
    guard let type = family.modelType else { return false }
    return batchedVisionFamilies[type] != nil
  }

  static func visionText(_ data: Data) throws -> Data {
    let family = try JSONDecoder().decode(VisionFamily.self, from: data)
    guard let type = family.modelType, let mapped = batchedVisionFamilies[type] else {
      return data
    }
    let root = try JSONDecoder().decode([String: JSONValue].self, from: data)
    var text: [String: JSONValue]
    if case .object(let nested) = root["text_config"] {
      text = nested
    } else {
      guard mapped == "qwen2", root["text_config"] == nil else {
        throw EstimationError.invalid("Provide text_config for the Qwen vision checkpoint.")
      }
      text = root
      text.removeValue(forKey: "vision_config")
    }
    text["model_type"] = .string(mapped)
    if text["dtype"] == nil { text["dtype"] = root["dtype"] }
    if text["torch_dtype"] == nil { text["torch_dtype"] = root["torch_dtype"] }
    return try JSONEncoder().encode(text)
  }

  private static func usesQwenVision(_ model: ModelDescriptor, metadata: Data) throws -> Bool {
    guard model.capabilities.vision else { return false }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let root = try decoder.decode(Discriminator.self, from: metadata)
    return Model.qwen35.contains(root.modelType) || root.modelType == "qwen4_exp"
      || batchedVisionFamilies[root.modelType] != nil
  }

  static func visionWeightPadding(model: ModelDescriptor) throws -> Int64? {
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let sizes = try safetensorSizes(in: directory)
    guard !sizes.isEmpty else { return nil }
    let resident = try qwenWeightBytes(sizes, pageSize: Int64(getpagesize()))
    log.debug("vision.resident_weights bytes=\(resident, privacy: .public)")
    // The catalog counts the entire directory, including tokenizer and configuration files.
    return max(0, resident - model.sizeBytes)
  }

  static func qwenWeightBytes(_ sizes: [String: Int64], pageSize: Int64) throws -> Int64 {
    let payload = try sizes.values.reduce(0) { try sum($0, $1) }
    var padding = try allocatorPadding(Array(sizes.values), pageSize: pageSize)
    let suffix = "linear_attn.in_proj_qkv.scales"
    for key in sizes.keys where key.hasSuffix(suffix) {
      let prefix = String(key.dropLast(suffix.count)) + "linear_attn.in_proj_"
      let names = ["qkv", "z", "b", "a"].map { prefix + $0 }
      // MLX can combine the four projections and replace their original buffers with views.
      // Reserve the larger allocation when the checkpoint also supports separate projections.
      for field in [".weight", ".scales", ".biases"] {
        let parts = names.compactMap { sizes[$0 + field] }
        guard parts.count == names.count else { continue }
        let bytes = try parts.reduce(0) { try sum($0, $1) }
        let separate = try allocatorPadding(parts, pageSize: pageSize)
        let combined = try allocatorPadding([bytes], pageSize: pageSize)
        padding = try sum(padding, max(0, combined - separate))
      }
    }
    return try sum(payload, padding)
  }
}
