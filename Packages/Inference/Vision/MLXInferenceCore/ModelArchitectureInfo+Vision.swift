//
//  ModelArchitectureInfo+Vision.swift
//  MLXInferenceCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels

private let log = AppLogger.logger(category: "ModelArchitectureInfoVision")

extension ModelArchitectureInfo {
  public var isGlm4VMoE: Bool {
    modelType == "glm4v_moe" && processorClass == "Glm4vProcessor" && supportsVision
  }

  public var requiresTextOnly: Bool {
    guard let modelType else { return false }
    return !supportsVision && ModelArchitectureProbe.textOnlyModelTypes.contains(modelType)
  }

  public init(
    modelType: String?,
    processorClass: String?,
    supportsVision: Bool,
    architectures: [String]? = nil,
    inklingContextLimit: Int? = nil,
    qwen3OmniContextLimit: Int? = nil
  ) {
    self.modelType = modelType
    self.processorClass = processorClass
    let ocr = Self.matchesOCR(modelType: modelType, architectures: architectures)
    let glm4v = modelType == "glm4v" && architectures == ["Glm4vForConditionalGeneration"]
    self.isDeepseekOCR = ocr
    self.isGlm4V = glm4v
    self.supportsVision = supportsVision || ocr || glm4v
    self.inklingContextLimit = inklingContextLimit
    self.qwen3OmniContextLimit = qwen3OmniContextLimit
  }

  private static func matchesOCR(modelType: String?, architectures: [String]?) -> Bool {
    let deepseekOCR =
      (modelType == "deepseekocr" || modelType == "deepseek_vl_v2")
      && architectures == ["DeepseekOCRForCausalLM"]
    return deepseekOCR
      || DeepseekOCR2VisionConfiguration.matches(modelType: modelType, architectures: architectures)
      || UnlimitedOCRBase.matches(modelType: modelType, architectures: architectures)
  }
}
