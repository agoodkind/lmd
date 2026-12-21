//
//  LMDModelTypes.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

public enum LMDModelTypes {
  public static func register() async {
    await VLMModelFactory.registerDeepSeekV41Vision()
    await VLMTypeRegistry.shared.registerModelType("glm5_next") { data in
      let config = try JSONDecoder.json5().decode(GLM5NextVisionConfiguration.self, from: data)
      return GLM5NextVision(config)
    }
    let processors = VLMProcessorTypeRegistry.shared
    await processors.registerProcessorType("Glm5NextProcessor") { data, tokenizer in
      let config = try JSONDecoder.json5().decode(GLM5NextImageConfiguration.self, from: data)
      return GLM5NextProcessor(config, tokenizer: tokenizer)
    }
    await LLMTypeRegistry.shared.registerModelType(KimiK2.modelType) { data in
      try KimiK2.create(data)
    }
    await LLMTypeRegistry.shared.registerModelType("flint") { data in
      let configuration = try JSONDecoder.json5().decode(FlintConfiguration.self, from: data)
      try configuration.validateModelConfiguration()
      return FlintModel(configuration)
    }
  }
}
