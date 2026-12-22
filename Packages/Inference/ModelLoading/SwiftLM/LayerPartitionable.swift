//
//  LayerPartitionable.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXInferenceCore
import MLXLMCommon
import MLXNN

private let log = AppLogger.logger(category: "LayerPartitionable")

protocol LayerPartitionable: Module {
  var gpuLayerCount: Int? { get set }
  var totalLayerCount: Int { get }
}

// MARK: - ModelContainer

extension ModelContainer {
  func setGPULayers(_ count: Int?) async -> Int? {
    await perform { context in
      let layers = context.model.modules().lazy.compactMap { $0 as? any LayerPartitionable }
      guard let model = layers.first else { return nil }
      model.gpuLayerCount = count.map { min(max(0, $0), model.totalLayerCount) }
      log.info(
        "model.layers_assigned gpu=\(model.gpuLayerCount ?? model.totalLayerCount, privacy: .public)"
      )
      return model.gpuLayerCount
    }
  }
}

func partitionedLayerCall<Result>(
  index: Int, gpuLayerCount: Int?, body: () -> Result
) -> Result {
  if let gpuLayerCount, index >= gpuLayerCount, !ExpertStreamingConfig.shared.isEnabled {
    return Device.withDefaultDevice(.cpu, body)
  }
  return body()
}
