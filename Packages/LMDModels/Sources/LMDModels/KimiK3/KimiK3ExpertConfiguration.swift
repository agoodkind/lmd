//
//  KimiK3ExpertConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

struct KimiK3ExpertConfiguration: Decodable {
  let countSetting: Int?
  let perTokenSetting: Int?
  let sharedSetting: Int?
  let intermediate: Int?
  let activation: String?
  let renormalize: KimiK3Flag?
  let scalingSetting: Float?
  let firstDenseSetting: Int?
  let frequencySetting: Int?
  let groupsSetting: Int?
  let selectedGroups: Int?
  let latentWidth: Int?
  let useLatentNorm: KimiK3Flag?

  enum CodingKeys: String, CodingKey {
    case countSetting = "num_experts"
    case perTokenSetting = "num_experts_per_token"
    case sharedSetting = "num_shared_experts"
    case intermediate = "moe_intermediate_size"
    case activation = "moe_router_activation_func"
    case renormalize = "moe_renormalize"
    case scalingSetting = "routed_scaling_factor"
    case firstDenseSetting = "first_k_dense_replace"
    case frequencySetting = "moe_layer_freq"
    case groupsSetting = "num_expert_group"
    case selectedGroups = "topk_group"
    case latentWidth = "routed_expert_hidden_size"
    case useLatentNorm = "latent_moe_use_norm"
  }

  struct Layout {
    let count: Int
    let perToken: Int
    let intermediate: Int
    let sharedWidth: Int
    let scaling: Float
    let groupCount: Int
    let selectedGroups: Int
    let renormalize: Bool
    let latentWidth: Int?
    let useLatentNorm: Bool
    let firstDense: Int
    let frequency: Int

    func includesLayer(_ index: Int) -> Bool {
      index >= firstDense && index.isMultiple(of: frequency)
    }
  }

  func layout(layerCount: Int) throws -> Layout? {
    let count = countSetting ?? 0
    let shared = sharedSetting ?? 0
    let perToken = perTokenSetting ?? KimiK3Dimensions.defaultFanout
    let firstDense = firstDenseSetting ?? 0
    let frequency = frequencySetting ?? 1
    let scaling = scalingSetting ?? 1
    let groups = groupsSetting ?? 1
    let selected = selectedGroups ?? 1
    let latentNorm = useLatentNorm == .enabled
    guard count >= 0, shared >= 0, firstDense >= 0, firstDense <= layerCount, frequency > 0,
      activation == nil || activation == "sigmoid"
    else { throw invalidExperts() }
    if count == 0 {
      guard shared == 0, latentWidth == nil, !latentNorm else { throw invalidExperts() }
      return nil
    }
    guard let intermediate, intermediate > 0, groups > 0, selected > 0, selected <= groups,
      count.isMultiple(of: groups), scaling.isFinite, scaling > 0,
      (latentWidth ?? 1) > 0, !latentNorm || latentWidth != nil
    else { throw invalidExperts() }
    let perGroup = count / groups
    guard groups == 1 || perGroup >= KimiK3Dimensions.groupTopK, perToken > 0,
      perToken <= selected * perGroup
    else { throw invalidExperts() }
    let (sharedWidth, overflow) = intermediate.multipliedReportingOverflow(by: shared)
    guard !overflow else { throw invalidExperts() }
    return Layout(
      count: count,
      perToken: perToken,
      intermediate: intermediate,
      sharedWidth: sharedWidth,
      scaling: scaling,
      groupCount: groups,
      selectedGroups: selected,
      renormalize: renormalize != .disabled,
      latentWidth: latentWidth,
      useLatentNorm: latentNorm,
      firstDense: firstDense,
      frequency: frequency)
  }

  private func invalidExperts() -> ModelFactoryError {
    .invalidConfiguration("Check the Kimi K3 expert schedule, groups, or latent dimensions.")
  }
}
