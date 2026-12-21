//
//  Glm4VCheckpoint.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Glm4VCheckpoint {
  static func canonical(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    guard checkpoint.perLayerQuantization == nil else {
      throw ModelFactoryError.invalidConfiguration("Use floating-point GLM-4V weights.")
    }
    return try checkpoint.mapNames { key in
      if key.hasSuffix(".rotary_emb.inv_freq") || key.hasSuffix(".embeddings.position_ids") {
        return nil
      }
      if key.hasPrefix("model.visual.") {
        return "vision_tower." + key.dropFirst("model.visual.".count)
      }
      if key.hasPrefix("model.language_model.") {
        return "language_model.model." + key.dropFirst("model.language_model.".count)
      }
      if key.hasPrefix("lm_head.") { return "language_model." + key }
      return key
    }
  }

  static func validate(_ checkpoint: ModelCheckpoint, model: Module) throws -> ModelCheckpoint {
    let convolutionRank = 4
    let projectionRank = 5
    let spatialAxis = 2
    let volumeAxes = [0] + Array(spatialAxis..<projectionRank) + [1]
    let imageAxes = [0] + Array(spatialAxis..<convolutionRank) + [1]
    var result = checkpoint
    let expected = Dictionary(
      uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
    for (key, shape) in expected {
      guard var tensor = result.weights[key],
        [.float16, .bfloat16, .float32].contains(tensor.dtype)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing or invalid GLM-4V tensor \(key).")
      }
      if tensor.shape != shape {
        if key == "vision_tower.patch_embed.proj.weight", tensor.ndim == projectionRank {
          tensor = tensor.transposed(axes: volumeAxes)
        } else if key == "vision_tower.downsample.weight", tensor.ndim == convolutionRank {
          tensor = tensor.transposed(axes: imageAxes)
        }
        guard tensor.shape == shape else {
          throw ModelFactoryError.invalidConfiguration(
            "Incorrect GLM-4V shape for \(key).")
        }
        result.weights[key] = tensor
      }
    }
    if let extra = result.weights.keys.first(where: { expected[$0] == nil }) {
      throw ModelFactoryError.invalidConfiguration("Unexpected GLM-4V tensor \(extra).")
    }
    return result
  }
}
