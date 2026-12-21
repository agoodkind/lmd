//
//  Glm4VMoEFeedForwardConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

struct Glm4VMoEFeedForwardConfiguration: Decodable, Sendable {
  private let metadata: Metadata

  private struct Metadata: Decodable, Sendable {
    let modelType: String
    let hiddenActivation: String
    let hiddenSize: Int
    let layerCount: Int
    let denseLayerCount: Int
    let intermediateSize: Int
    let expertSize: Int
    let routedExperts: Int
    let sharedExperts: Int
    let expertsPerToken: Int
    let groupCount: Int
    let selectedGroups: Int
    let normalizeTopK: Bool
    let routedScaling: Float

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case hiddenActivation = "hidden_act"
      case hiddenSize = "hidden_size"
      case layerCount = "num_hidden_layers"
      case denseLayerCount = "first_k_dense_replace"
      case intermediateSize = "intermediate_size"
      case expertSize = "moe_intermediate_size"
      case routedExperts = "n_routed_experts"
      case sharedExperts = "n_shared_experts"
      case expertsPerToken = "num_experts_per_tok"
      case groupCount = "n_group"
      case selectedGroups = "topk_group"
      case normalizeTopK = "norm_topk_prob"
      case routedScaling = "routed_scaling_factor"
    }
  }

  var hiddenSize: Int { metadata.hiddenSize }
  var activeExpertWidth: Int {
    max(
      metadata.intermediateSize,
      metadata.expertSize * (metadata.expertsPerToken + metadata.sharedExperts))
  }
  var expertsPerToken: Int { metadata.expertsPerToken }

  init(from decoder: any Decoder) throws {
    metadata = try Metadata(from: decoder)
    guard metadata.modelType == "glm4v_moe_text", metadata.hiddenActivation == "silu",
      metadata.hiddenSize > 0, metadata.layerCount > 0,
      (0..<metadata.layerCount).contains(metadata.denseLayerCount),
      (1...Glm4VLimits.expertWidth).contains(metadata.intermediateSize),
      (1...Glm4VLimits.expertWidth).contains(metadata.expertSize),
      (Glm4VLimits.minimumExperts...Glm4VLimits.maxExperts).contains(metadata.routedExperts),
      (1...Glm4VLimits.maxShared).contains(metadata.sharedExperts),
      (1...metadata.routedExperts).contains(metadata.expertsPerToken),
      metadata.groupCount == 1, metadata.selectedGroups == 1,
      metadata.routedScaling.isFinite, metadata.routedScaling > 0
    else {
      throw ModelFactoryError.invalidConfiguration("Check GLM-4V MoE expert settings.")
    }
  }

  func usesExperts(at layerIndex: Int) -> Bool {
    layerIndex >= metadata.denseLayerCount
  }

  func makeLayer(at layerIndex: Int) throws -> any UnaryLayer {
    guard (0..<metadata.layerCount).contains(layerIndex) else {
      throw ModelFactoryError.invalidConfiguration("Check the GLM-4V MoE layer index.")
    }
    if usesExperts(at: layerIndex) {
      let gate = GLM4MoEGate(
        hiddenSize: hiddenSize,
        nRoutedExperts: metadata.routedExperts,
        topK: metadata.expertsPerToken,
        normTopkProb: metadata.normalizeTopK,
        routedScalingFactor: metadata.routedScaling,
        nGroup: metadata.groupCount,
        topkGroup: metadata.selectedGroups,
        scoringFunc: "sigmoid",
        visionRouting: true)
      return GLM4MoE(
        hiddenSize: hiddenSize,
        expertSize: metadata.expertSize,
        routedExperts: metadata.routedExperts,
        sharedExperts: metadata.sharedExperts,
        gate: gate)
    }
    return GLM4MoEMLP(hiddenSize: hiddenSize, intermediateSize: metadata.intermediateSize)
  }

  func stackExperts(in checkpoint: ModelCheckpoint, layerPath: String) throws -> ModelCheckpoint {
    guard checkpoint.perLayerQuantization == nil else {
      throw ModelFactoryError.invalidConfiguration("Use floating-point GLM-4V MoE experts.")
    }
    let prefix = "\(layerPath).mlp.experts."
    let count = checkpoint.weights.keys.count { $0.hasPrefix(prefix) }
    guard checkpoint.weights[prefix + "0.gate_proj.weight"] != nil else {
      throw ModelFactoryError.invalidConfiguration(
        "Use unfused GLM-4.5V expert projections at \(layerPath).")
    }
    let experts = metadata.routedExperts
    guard count == experts * Glm4VLimits.expertProjections else {
      throw ModelFactoryError.invalidConfiguration(
        "Check all GLM-4V MoE expert projections at \(layerPath).")
    }
    let width = metadata.expertSize
    let projections = [
      ("gate_proj", [width, hiddenSize]), ("up_proj", [width, hiddenSize]),
      ("down_proj", [hiddenSize, width]),
    ]
    var result = checkpoint
    for (projection, shape) in projections {
      let destination = "\(layerPath).mlp.switch_mlp.\(projection).weight"
      guard result.weights[destination] == nil else {
        throw ModelFactoryError.invalidConfiguration(
          "Duplicate GLM-4V MoE weight \(destination).")
      }
      var tensors: [MLXArray] = []
      for expert in 0..<experts {
        let name = "\(prefix)\(expert).\(projection).weight"
        guard let tensor = result.weights.removeValue(forKey: name),
          tensor.shape == shape, tensor.dtype.isFloatingPoint,
          tensors.first == nil || tensors.first?.dtype == tensor.dtype
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Check GLM-4V MoE expert weight \(name).")
        }
        tensors.append(tensor)
      }
      result.weights[destination] = stacked(tensors)
    }
    return result
  }
}
