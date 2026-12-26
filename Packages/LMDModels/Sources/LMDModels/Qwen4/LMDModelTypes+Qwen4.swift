//
//  LMDModelTypes+Qwen4.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import MLXVLM

extension LMDModelTypes {
  private struct ProcessorMetadata: Decodable {
    let processorClass: String?

    enum CodingKeys: String, CodingKey {
      case processorClass = "processor_class"
    }
  }

  private static let visionFamilies = ["qwen4_exp", "qwen4_moe"]
  private static let visionResolvers: Void = {
    let loaders = VLMProcessorLoadingRegistry.shared
    let types = Dictionary(uniqueKeysWithValues: visionFamilies.map { ($0, "Qwen4VLProcessor") })
    loaders.register(ModelTypeProcessorResolver(processorTypes: types))
    loaders.registerContextLoader(for: "gguf", loader: GGUFVision.loadContext)
  }()

  static func registerQwen4Vision() async {
    _ = visionResolvers
    await VLMTypeRegistry.shared.registerModelType("qwen4_exp") { data in
      try Qwen4MoE.makeFlashNext(data)
    }
    await VLMTypeRegistry.shared.registerModelType("qwen4_moe") { data in
      try Qwen4MoEVisionModel.makeModel(data)
    }
    let processors = VLMProcessorTypeRegistry.shared
    await processors.registerProcessorType("Qwen4VLProcessor") { data, tokenizer in
      let decoder = JSONDecoder.json5()
      let metadata = try decoder.decode(ProcessorMetadata.self, from: data)
      let settings = try decoder.decode(Qwen3VLProcessorConfiguration.self, from: data)
      return Qwen4VLProcessor(settings, tokenizer: tokenizer, declaredType: metadata.processorClass)
    }
  }
}
