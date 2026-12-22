//
//  MiMoV2FlashConfiguration+Weights.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLX
import MLXLMCommon

extension MiMoV2FlashConfiguration: ModelConfigurationValidating {
  var isConvertedV2: Bool { modelType == "mimo_v2" }

  private var tensorLayout: MiMoLayout? {
    MiMoLayout(
      dimensions: .init(
        vocabulary: vocabularySize,
        hidden: hiddenSize,
        intermediate: intermediateSize,
        moeIntermediate: moeIntermediateSize),
      full: .init(
        queries: attentionHeads,
        keys: kvHeads,
        width: headDim,
        values: vHeadDim,
        hasSink: addFullAttentionSinkBias),
      local: .init(
        queries: swaAttentionHeads,
        keys: swaKvHeads,
        width: swaHeadDim,
        values: swaVHeadDim,
        hasSink: addSwaAttentionSinkBias),
      attentionPattern: hybridLayerPattern,
      expertPattern: moeLayerFreq,
      experts: nRoutedExperts,
      layerCount: hiddenLayers,
      epsilon: layernormEpsilon,
      positions: maxPositionEmbeddings,
      window: slidingWindowSize)
  }

  public func validateModelConfiguration() throws {
    guard isConvertedV2 else { return }
    _ = try validatedLayout()
  }

  func validatedLayout() throws -> MiMoLayout {
    guard architectures == ["MiMoV2ForCausalLM"], attentionBias != true,
      tieWordEmbeddings != true, hiddenAct == "silu",
      let layout = tensorLayout
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the MiMo V2 text architecture, layer counts and attention patterns.")
    }
    try withMiMoValidation {
      try MiMoTensor.validateAttention(
        attentionValueScale: attentionValueScale,
        partialRotaryFactor: partialRotaryFactor,
        theta: (ropeTheta, swaRopeTheta),
        parameters: [ropeParameters, ropeScaling],
        heads: layout.heads)
      try layout.validateRouting(
        topK: numExpertsPerTok,
        shared: nSharedExperts,
        groups: (nGroup, topkGroup),
        scoring: (topkMethod, scoringFunc),
        scale: routedScalingFactor)
    }
    return layout
  }

  func mergeSplitExperts(in weights: inout [String: MLXArray]) throws {
    try withMiMoValidation {
      try MiMoTensor.mergeSplitExperts(&weights, layers: hiddenLayers, experts: nRoutedExperts)
    }
  }
}

// MARK: - MiMoLayout

extension MiMoLayout {
  func validateTensors(
    _ tensors: [String: MiMoTensor],
    settings: BaseConfiguration.PerLayerQuantization?,
    streamed: Bool
  ) throws {
    try withMiMoValidation {
      try MiMoTensor.validate(
        tensors,
        dimensions: dimensions,
        layers: layers,
        streamed: streamed
      ) { path in
        let packing = settings?.quantization(layer: path)?.expertQuantization
        if case .quantize? = settings?.perLayerQuantization[path] { return (packing, true) }
        return (packing, false)
      }
    }
  }
}

private func withMiMoValidation(_ validate: () throws -> Void) throws {
  do {
    try validate()
  } catch let error as MiMoTensor.Invalid {
    throw ModelFactoryError.invalidConfiguration(error.reason)
  }
}

// MARK: - MiMoV2FlashModel

extension MiMoV2FlashModel: CheckedExpertModel {
  public convenience init(_ config: MiMoV2FlashConfiguration) {
    self.init(config, streaming: nil)
  }

  public var excludedCheckpointNamespaces: [String] { expertStreaming?.namespaces ?? [] }

  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    guard configuration.isConvertedV2 else {
      var result = checkpoint
      result.weights = try sanitize(weights: checkpoint.weights)
      return result
    }
    try configuration.validatedLayout().validateTensors(
      checkpoint.weights.mapValues { MiMoTensor(shape: $0.shape, dtype: $0.dtype) },
      settings: checkpoint.perLayerQuantization,
      streamed: expertStreaming != nil)
    return checkpoint
  }
}
