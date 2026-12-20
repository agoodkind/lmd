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

public enum LMDModelTypes {
  public static func register() async {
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
