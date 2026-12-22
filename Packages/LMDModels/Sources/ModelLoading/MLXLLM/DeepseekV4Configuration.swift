//
//  DeepseekV4Configuration.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLXLMCommon

public typealias DeepseekV4Configuration = DeepseekV4Settings<JSONValue>
public typealias DeepseekV4Layout = LMDWeights.DeepseekV4Layout
public typealias HyperConnectionLayout = LMDWeights.HyperConnectionLayout

extension DeepseekV4Settings: ModelConfigurationValidating where Metadata == JSONValue {
  public func validateModelConfiguration() throws {
    try validate(null: .null, invalid: ModelFactoryError.invalidConfiguration)
  }

  public var hasLegacyProMetadata: Bool {
    let groupSize = 64
    let bits = 8
    return hasLegacyProMetadata(affine: [
      "group_size": .int(groupSize), "bits": .int(bits), "mode": .string("affine"),
    ])
  }
}
