//
//  MiMoLayout.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

/// MiMo V2 selects the attention window and expert routing independently for each layer.
public struct MiMoLayout {
  public let dimensions: MiMoTensor.Dimensions
  public let heads: [MiMoTensor.Attention]
  public let layers: [MiMoTensor.Layer]
  public let expertLayers: [Int]
  private let experts: Int?

  public init?(
    dimensions: MiMoTensor.Dimensions,
    full: MiMoTensor.Attention,
    local: MiMoTensor.Attention,
    attentionPattern: [Int],
    expertPattern: [Int],
    experts: Int?,
    layerCount: Int,
    epsilon: Float,
    positions: Int,
    window: Int
  ) {
    func validPattern(_ pattern: [Int]) -> Bool {
      pattern.count == layerCount && pattern.allSatisfy { $0 == 0 || $0 == 1 }
    }
    guard layerCount > 0, dimensions.hidden > 0, dimensions.vocabulary > 0,
      dimensions.intermediate > 0, epsilon > 0, positions > 0, window > 0,
      validPattern(attentionPattern), validPattern(expertPattern)
    else { return nil }
    self.dimensions = dimensions
    self.experts = experts
    heads = [full, local]
    expertLayers = expertPattern.indices.filter { expertPattern[$0] == 1 }
    layers = attentionPattern.indices.map { index in
      MiMoTensor.Layer(
        attention: attentionPattern[index] == 1 ? local : full,
        experts: expertPattern[index] == 1 ? experts : nil
      )
    }
  }

  public func validateRouting(
    topK: Int,
    shared: Int?,
    groups: (count: Int, selected: Int),
    scoring: (method: String, function: String),
    scale: Float?
  ) throws(MiMoTensor.Invalid) {
    guard !expertLayers.isEmpty else { return }
    guard let experts, topK > 0, experts >= topK, dimensions.moeIntermediate > 0,
      shared == nil, groups.count == 1, groups.selected == 1,
      scoring.method == "noaux_tc", scoring.function == "sigmoid", (scale ?? 1) > 0
    else {
      throw MiMoTensor.Invalid(reason: "Check the MiMo V2 expert routing settings.")
    }
  }
}
