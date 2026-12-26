//
//  DecisionDescriptor.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

/// LMD uses the checkpoint metadata to distinguish decision models from chat models.
struct DecisionDescriptor: Decodable, Sendable {
  let modelType: String
  let autoModel: String?
  let architectures: [String]

  var isDecision: Bool {
    autoModel?.hasSuffix("D1Model") == true || autoModel?.hasSuffix("D1OmniModel") == true
      || modelType == "d1_omni" || architectures.contains("D1Model")
      || architectures.contains("D1OmniModel")
  }

  /// The library loads D1 with an LFM2-VL backbone and D1 Omni.
  var isSupported: Bool {
    switch modelType {
    case "lfm2_vl", "lfm2-vl": autoModel?.hasSuffix("D1Model") == true
    case "d1_omni": true
    default: false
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
    let container = try decoder.container(keyedBy: CodingKeys.self)
    modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? ""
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
  }
}
