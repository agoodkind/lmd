//
//  ModelCheckpoint+Qwen4.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX

extension ModelCheckpoint {
  // Splitting a row shard would overwrite an existing table or its quantization settings.
  func qwen4HeadNames(
    prefix: String, indices: Range<Int>, weights: [String: MLXArray]
  ) throws -> [String] {
    try indices.map { index in
      let name = prefix + String(index)
      guard weights[name + ".weight"] == nil, weights[name + ".scales"] == nil,
        weights[name + ".biases"] == nil, perLayerQuantization?.perLayerQuantization[name] == nil
      else {
        throw ModelFactoryError.invalidConfiguration(
          "qwen4_exp: choose either row shards or per-head tables for \(prefix)")
      }
      return name
    }
  }
}
