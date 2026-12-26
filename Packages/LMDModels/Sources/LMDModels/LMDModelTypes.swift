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
    await ModernBert.registerModelType()
    await registerLanguageModels()
    await registerVisionModels()
  }

  private static func registerVisionModels() async {
    await registerDeepseekOCR()
    await registerDotsOcr()
    await registerGlm4V()
    await registerQwen4Vision()
    await Qwen3OmniChatAdmission.registerModelTypes()
    await InklingModelAdmission.registerModelTypes()
    for key in ["inkling2", "inkling2_loop"] {
      await VLMTypeRegistry.shared.registerModelType(key) { data in
        let config = try JSONDecoder.json5().decode(Inkling2Configuration.self, from: data)
        return ConvertedInkling2(config)
      }
    }
    await VLMModelFactory.registerDeepSeekV41Vision()
    await VLMTypeRegistry.shared.registerModelType("glm5_next") { data in
      let config = try JSONDecoder.json5().decode(GLM5NextVisionConfiguration.self, from: data)
      return GLM5NextVision(config)
    }
    let processors = VLMProcessorTypeRegistry.shared
    await processors.registerProcessorType("Gemma4Processor", creator: Gemma4VideoProcessor.init)
    await VLMTypeRegistry.shared.registerModelType("minimax_m3_vl") { data in
      let config = try JSONDecoder.json5().decode(MiniMaxM3VLConfiguration.self, from: data)
      return MiniMaxM3VL(config)
    }
    await processors.registerProcessorType("MiniMaxM3VLProcessor") { data, tokenizer in
      let config = try JSONDecoder.json5().decode(
        MiniMaxM3VLProcessorConfiguration.self,
        from: data
      )
      return MiniMaxM3VLProcessor(config, tokenizer: tokenizer)
    }
    await processors.registerProcessorType("Glm5NextProcessor") { data, tokenizer in
      let config = try JSONDecoder.json5().decode(GLM5NextImageConfiguration.self, from: data)
      return GLM5NextProcessor(config, tokenizer: tokenizer)
    }
  }

  private static func registerLanguageModels() async {
    for key in ["kimi_k3", "kimi_k31"] {
      await LLMTypeRegistry.shared.registerModelType(key) { data in
        try KimiK3TextModel.create(configuration: data)
      }
    }
    // LMD's Qwen4 decoder can update the indexer separately for each request in a batch.
    for key in ["qwen4_moe", "qwen4_moe_text"] {
      await LLMTypeRegistry.shared.registerModelType(key, creator: Qwen4MoEModel.create)
    }
    await registerText(["mimo_v2"], MiMoV2FlashModel.init)
    await registerText(["deepseek_v4"], DeepseekV4Model.init)
    await registerText(["deepseek_v41", "deepseek_v41_text"], DeepseekV41Model.init)
    await registerText(["glm5_next", "glm5_next_text"], GLM5NextModel.init)
    for key in ["minimax_m3", "minimax_m3_vl"] {
      await LLMTypeRegistry.shared.registerModelType(key) { data in
        try MiniMaxM3Model.create(data)
      }
    }
    await LLMTypeRegistry.shared.registerModelType(KimiK2.modelType) { data in
      try KimiK2.create(data)
    }
    await registerText(["flint"], FlintModel.init)
  }

  private static func registerText<Configuration: Decodable & ModelConfigurationValidating>(
    _ names: [String],
    _ makeModel: @escaping @Sendable (Configuration) -> any LanguageModel
  ) async {
    for name in names {
      await LLMTypeRegistry.shared.registerModelType(name) { data in
        let configuration = try JSONDecoder.json5().decode(Configuration.self, from: data)
        try configuration.validateModelConfiguration()
        return makeModel(configuration)
      }
    }
  }
}
