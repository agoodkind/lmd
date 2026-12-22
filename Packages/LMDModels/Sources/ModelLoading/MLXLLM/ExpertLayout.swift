//
//  ExpertLayout.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import LMDWeights
import MLX
import MLXLMCommon

public typealias Qwen4ExpertReservation = LMDWeights.ExpertReservation
public typealias Qwen4ExpertError = LMDGGUF.ExpertCheckpointError

/// Tensor sizes and activation precision from validated converted MiMo V2 headers.
public typealias MiMoV2Storage = LMDWeights.ExpertStorage

extension MiMoV2Storage {
  public static func inspect(
    directory: URL,
    configuration: Data,
    streamExperts: Bool
  ) throws -> (storage: Self, experts: Qwen4ExpertReservation?) {
    if streamExperts {
      let layout = try ExpertLayout(directory: directory, data: configuration)
      guard case .mimo = layout.target, let storage = layout.storage else {
        throw ModelFactoryError.invalidConfiguration("Select converted MiMo V2 weights.")
      }
      return (storage, layout.reservation)
    }
    return (try residentStorage(directory: directory, configuration: configuration), nil)
  }

  private static func residentStorage(directory: URL, configuration: Data) throws -> Self {
    let decoder = JSONDecoder.json5()
    let config = try decoder.decode(MiMoV2FlashConfiguration.self, from: configuration)
    guard config.isConvertedV2 else {
      throw ModelFactoryError.invalidConfiguration("Select converted MiMo V2 weights.")
    }
    let layout = try config.validatedLayout()
    let base = try decoder.decode(BaseConfiguration.self, from: configuration)
    var headers = [String: ExpertTensor.Header]()
    _ = try ExpertTensor.collect(
      directory: directory,
      files: safetensorWeightURLs(in: directory),
      experts: config.nRoutedExperts ?? 0,
      strictIndex: false
    ) { headers[$0] = $1 }
    return try ExpertStorage.miMo(headers: headers, streamed: false) { tensors in
      try layout.validateTensors(tensors, settings: base.perLayerQuantization, streamed: false)
    }
  }
}

// MARK: - BaseConfiguration.Quantization

extension BaseConfiguration.Quantization {
  var expertQuantization: ExpertQuantization {
    ExpertQuantization(groupSize: groupSize, bits: bits, mode: mode)
  }
}

// MARK: - ExpertLayout

struct ExpertLayout {
  enum Target {
    case qwen4(Qwen4MoEConfiguration)
    case qwen35(Qwen35Configuration)
    case mimo(MiMoV2FlashConfiguration)
    case deepseek(DeepseekV4Configuration)
  }

  let plan: ExpertPlan
  var reservation: Qwen4ExpertReservation { plan.reservation }
  let target: Target
  let storage: ExpertStorage?

  func makeModel(registry: ModelTypeRegistry<LanguageModel>, data: Data) async throws
    -> any LanguageModel
  {
    let streaming = Qwen4ExpertStreaming(layout: self)
    switch target {
    case .qwen4(let config): return Qwen4MoEModel(config, streaming: streaming)
    case .qwen35(let config): return Qwen35MoEModel(config, streaming: streaming)
    case .mimo(let config): return MiMoV2FlashModel(config, streaming: streaming)
    case .deepseek:
      return try await Qwen4ExpertStreaming.$loadingDeepSeek.withValue(streaming) {
        try await registry.createModel(configuration: data, modelType: "deepseek_v4")
      }
    }
  }

  init(directory: URL, data: Data) throws {
    let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
    let indices: [Int]
    let hidden: Int
    let experts: Int
    let topK: Int
    let intermediate: Int
    let model: ExpertCheckpoint.Model
    target = try Self.decode(base.modelType, data: data)
    switch target {
    case .qwen4(let config):
      model = .qwen4
      hidden = config.hiddenSize
      experts = config.numExperts
      topK = config.numExpertsPerTok
      intermediate = config.moeIntermediateSize
      indices = Array(0..<config.numHiddenLayers)
    case .qwen35(let config):
      let text = config.textConfig
      try Self.validateQwen35(text)
      model = .qwen35(excluding: Qwen35CheckpointPolicy.excludedTargetNamespaces)
      hidden = text.hiddenSize
      experts = text.numExperts
      topK = text.numExpertsPerTok
      intermediate = text.moeIntermediateSize
      indices = Array(0..<text.hiddenLayers)
    case .mimo(let config):
      let layout = try config.validatedLayout()
      indices = layout.expertLayers
      guard !indices.isEmpty, let count = config.nRoutedExperts else {
        throw ModelFactoryError.invalidConfiguration("MiMo V2 needs at least one expert layer.")
      }
      model = .miMo { tensors in
        try layout.validateTensors(tensors, settings: base.perLayerQuantization, streamed: false)
      }
      hidden = config.hiddenSize
      experts = count
      topK = config.numExpertsPerTok
      intermediate = config.moeIntermediateSize
    case .deepseek(let config):
      model = .deepSeek
      hidden = config.hiddenSize
      experts = config.experts
      topK = config.topK
      intermediate = config.intermediate
      indices = Array(0..<config.layers)
    }
    let checkpoint = try ExpertCheckpoint(
      directory: directory,
      files: safetensorWeightURLs(in: directory),
      model: model,
      indices: indices,
      hidden: hidden,
      intermediate: intermediate,
      experts: experts,
      topK: topK
    ) { path in
      base.perLayerQuantization?.quantization(layer: path)?.expertQuantization
    }
    plan = checkpoint.plan
    storage = checkpoint.storage
  }

  private static func decode(_ modelType: String, data: Data) throws -> Target {
    let decoder = JSONDecoder.json5()
    switch modelType {
    case "qwen4_moe", "qwen4_moe_text":
      return .qwen4(try Qwen4MoEConfiguration.decode(data, using: decoder))
    case "qwen3_5_moe":
      return .qwen35(try decoder.decode(Qwen35Configuration.self, from: data))
    case "mimo_v2":
      return .mimo(try decoder.decode(MiMoV2FlashConfiguration.self, from: data))
    case "deepseek_v4":
      let config = try decoder.decode(DeepseekV4Configuration.self, from: data)
      try config.validateModelConfiguration()
      guard !config.hasLegacyProMetadata else {
        throw Qwen4ExpertError.invalid(
          "Use converted DeepSeek V4 weights with explicit expert quantization."
        )
      }
      return .deepseek(config)
    default:
      throw Qwen4ExpertError.invalid(
        "Use Qwen4 MoE, Qwen3.5 MoE, converted MiMo V2 or converted DeepSeek V4 safetensors."
      )
    }
  }

  private static func validateQwen35(_ text: Qwen35TextConfiguration) throws {
    let dimensions = [
      text.hiddenSize, text.hiddenLayers, text.vocabularySize, text.attentionHeads, text.kvHeads,
      text.numExperts, text.numExpertsPerTok, text.moeIntermediateSize,
      text.sharedExpertIntermediateSize,
    ]
    guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
      text.numExpertsPerTok <= text.numExperts,
      text.attentionHeads.isMultiple(of: text.kvHeads),
      (text.headDim ?? text.hiddenSize / text.attentionHeads) > 0
    else { throw Qwen4ExpertError.invalid("Check the Qwen3.5 MoE text and expert dimensions.") }
    if text.resolvedLayerTypes.contains(HybridAttentionSchedule.linearAttention) {
      let recurrent = [
        text.linearNumKeyHeads, text.linearNumValueHeads, text.linearKeyHeadDim,
        text.linearValueHeadDim, text.linearConvKernelDim,
      ]
      guard recurrent.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
        text.linearNumValueHeads.isMultiple(of: text.linearNumKeyHeads)
      else { throw Qwen4ExpertError.invalid("Check the Qwen3.5 MoE recurrent dimensions.") }
    }
  }
}
