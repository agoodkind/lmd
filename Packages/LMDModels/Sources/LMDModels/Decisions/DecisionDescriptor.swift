//
//  DecisionDescriptor.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

enum DecisionArchitecture: Sendable, Equatable {
  /// D1 scores the possible answers at the final position in each prompt.
  case d1
  /// D1 Omni reads the question in both directions before it scores the answers.
  case d1Omni
  case lfm3
  case lfm3Omni
}

// MARK: - DecisionDescriptor

/// LMD uses the checkpoint metadata to distinguish decision models from chat models.
struct DecisionDescriptor: Decodable, Sendable {
  let modelType: String
  let autoModel: String?
  let architectures: [String]
  let settings: D1SetSettings?

  var isDecision: Bool {
    settings != nil || autoModel?.hasSuffix("D1Model") == true
      || autoModel?.hasSuffix("D1OmniModel") == true || modelType == "d1_omni"
      || architectures.contains("D1Model") || architectures.contains("D1OmniModel")
  }

  /// LFM3 chat models share these model types but omit the decision settings.
  var architecture: DecisionArchitecture? {
    switch modelType {
    case "lfm2_vl", "lfm2-vl":
      autoModel?.hasSuffix("D1Model") == true ? .d1 : nil
    case "d1_omni":
      .d1Omni
    case "lfm3_vl":
      settings == nil ? nil : .lfm3
    case "lfm3_omni":
      settings == nil ? nil : .lfm3Omni
    default:
      nil
    }
  }

  var unsupportedMessage: String {
    let suffix = autoModel.map { " with AutoModel '\($0)'" } ?? ""
    return "Unsupported decision model type '\(modelType)'\(suffix)."
  }

  private enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case autoMap = "auto_map"
    case architectures
  }

  init(from decoder: Decoder) throws {
    try self.init(from: decoder, allowUnrelated: false)
  }

  init(from decoder: Decoder, allowUnrelated: Bool) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    if allowUnrelated {
      modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? ""
    } else {
      modelType = try container.decode(String.self, forKey: .modelType)
    }
    let modelClass: String?
    if case .object(let mapping) = try container.decodeIfPresent(JSONValue.self, forKey: .autoMap),
      case .string(let name) = mapping["AutoModel"]
    {
      modelClass = name
    } else {
      modelClass = nil
    }
    autoModel = modelClass
    architectures = try container.decodeIfPresent([String].self, forKey: .architectures) ?? []
    if ["lfm3_vl", "lfm3_omni"].contains(modelType),
      architectures.contains("D1Model") || modelClass?.hasSuffix("D1Model") == true
    {
      settings = try D1SetSettings(from: decoder)
    } else {
      settings = nil
    }
  }
}
