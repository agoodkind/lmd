//
//  LlamaPartition+Hybrid.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "HybridPartition")

// MARK: - LlamaPartition

extension LlamaPartition {
  struct HybridLayers {
    let text: Qwen35TextConfiguration
    let blocks: [(Int, Qwen35PartitionBlock)]
    var hasRecurrentLayers: Bool { text.resolvedLayerTypes.contains("linear_attention") }

    init(configuration: Data, range: Range<Int>, reader: inout LlamaPartitionWeights) throws {
      let metadata = try Qwen35PartitionConfiguration(configuration: configuration)
      let decoder = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: configuration)
      text = decoder
      blocks = try range.map { index in
        try Task.checkCancellation()
        return (index, try reader.hybridLayer(index, metadata: metadata, text: decoder))
      }
      log.debug("cluster.hybrid_layers count=\(range.count, privacy: .public)")
    }
  }

  // Attention history can be sliced at any position. Recurrent layers must agree on
  // a complete state before the last prompt token or after the whole prompt.
  struct RecurrentPrompts {
    private var beforeLast: [Int: KVCache] = [:]
    private var complete: [Int: KVCache] = [:]

    mutating func forward(
      _ input: MLXArray, layers: HybridLayers, caches: inout [Int: KVCache], prompt: Bool
    ) throws -> MLXArray {
      var hidden = input
      for (index, block) in layers.blocks {
        try Task.checkCancellation()
        let cache = caches[index] ?? block.newCache()
        caches[index] = cache
        if prompt {
          let result = try block.prefill(hidden, cache: cache)
          hidden = result.output
          if block.isLinear {
            beforeLast[index] = result.beforeLast
            complete[index] = cache.copy()
          }
        } else {
          hidden = block(hidden, cache: cache)
        }
      }
      if prompt {
        let saved = beforeLast.values.flatMap(\.state) + complete.values.flatMap(\.state)
        if !saved.isEmpty { try checkedEval(hidden, saved) }
      }
      return hidden
    }

    mutating func restore(
      _ source: Self, length: Int, prefix: Int, caches: inout [Int: KVCache]
    ) throws {
      guard !source.complete.isEmpty else { return }
      if prefix == length {
        beforeLast = source.beforeLast
        complete = source.complete
      } else {
        guard prefix == length - 1, source.beforeLast.count == source.complete.count else {
          throw InvalidInput("Choose a prefix with a saved recurrent state.")
        }
        complete = source.beforeLast
      }
      // Only the live caches change during a request. Keep the saved states immutable.
      caches = complete.mapValues { $0.copy() }
    }
  }
}
