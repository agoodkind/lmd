//
//  PromptCacheEntry+Blocks.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

enum PromptTensor {
  static let rank = 4
  static let keyValueCount = 2
  static let tokenAxis = 2
  static let rotatingSettings = 2
}

// MARK: - PromptCacheEntry

extension PromptCacheEntry {
  public mutating func shareBlocks(with entries: [Self], cache: [KVCache]) {
    let width = PromptCacheBlock.size
    guard tokens.count >= width, cache.count == states.count, blocks.isEmpty else { return }
    var rows = [[MLXArray]](repeating: [], count: cache.count)
    for (position, layer) in cache.enumerated() where !layer.recurrentPromptState {
      if let format = CompressedPromptLayer(layer) {
        guard format.accepts(states[position], metadata: metaStates[position], length: tokens.count)
        else { return }
        rows[position] = Array(states[position].prefix(format.tokenTensorCount))
      } else if type(of: layer) == KVCacheSimple.self,
        states[position].count == PromptTensor.keyValueCount,
        states[position].allSatisfy({ tensor in
          tensor.ndim == PromptTensor.rank && tensor.dim(PromptTensor.tokenAxis) == tokens.count
        })
      {
        rows[position] = states[position]
      } else {
        // A rotating layer can have a different token order or an incomplete prefix.
        return
      }
    }
    guard rows.contains(where: { !$0.isEmpty }) else { return }
    let candidates = entries.compactMap { entry -> ArraySlice<PromptCacheBlock>? in
      guard !entry.blocks.isEmpty, entry.digest == digest, entry.visionDelta == visionDelta,
        entry.compatible(with: cache)
      else { return nil }
      let common = zip(entry.tokens, tokens).prefix { $0 == $1 }.count / width
      return entry.blocks.prefix(common)
    }
    for start in stride(from: 0, to: tokens.count, by: width) {
      let range = start..<min(start + width, tokens.count)
      let index = blocks.count
      var seen = Set<ObjectIdentifier>()
      var shared: PromptCacheBlock?
      for prefix in candidates where index < prefix.count {
        let block = prefix[index]
        if seen.insert(ObjectIdentifier(block)).inserted, block.matches(rows, range: range) {
          shared = block
          break
        }
      }
      blocks.append(shared ?? PromptCacheBlock(rows, range: range))
    }
    // Keep only recurrent layers and calibration vectors in the branch's private arrays.
    states = states.indices.map { Array(states[$0].dropFirst(rows[$0].count)) }
  }

  private func restoredLayer(_ layer: Int, length: Int) -> [MLXArray] {
    guard let first = blocks.first else { return states[layer] }
    let count = (length + PromptCacheBlock.size - 1) / PromptCacheBlock.size
    let rows = first.layers[layer].indices.map { part in
      let arrays = blocks.prefix(count).map { $0.layers[layer][part] }
      return concatenated(arrays, axis: PromptTensor.tokenAxis)[0..., 0..., ..<length]
    }
    return rows + states[layer]
  }

  public func restoreLayers(into cache: [KVCache], length: Int) {
    for position in cache.indices {
      var layer = cache[position]
      let saved = restoredLayer(position, length: length)
      if layer is IndexerPromptLayer {
        layer.state = saved.map { $0[0..., ..<length, 0...] }
        continue
      }
      layer.state = saved.map(detachedArray)
      // ArraysCache rejects metadata assignments. Its state belongs to a single boundary.
      if layer.recurrentPromptState { continue }
      if !blocks.isEmpty, let format = CompressedPromptLayer(layer) {
        layer.metaState = format.metadata(metaStates[position], length: length)
      } else {
        layer.metaState = metaStates[position]
        if length < tokens.count, blocks.isEmpty { layer.trim(tokens.count - length) }
      }
    }
  }

  public func compatible(with cache: [KVCache]) -> Bool {
    guard classes.count == cache.count else { return false }
    for (position, layer) in cache.enumerated() {
      guard classes[position] == ObjectIdentifier(type(of: layer)) else { return false }
      if let recurrent = layer as? ArraysCache, recurrent.recurrentState != stateFormat {
        return false
      }
      if layer.compressedPromptState {
        guard let format = CompressedPromptLayer(layer) else { return false }
        if let first = blocks.first {
          let size = PromptCacheBlock.size
          let metadata = format.metadata(metaStates[position], length: size)
          guard
            format.accepts(
              first.layers[position] + states[position], metadata: metadata, length: size)
          else { return false }
        } else if !format.accepts(
          states[position], metadata: metaStates[position], length: tokens.count)
        {
          return false
        }
      }
      // Keep and capacity affect token history. The allocation step comes from the snapshot.
      if layer is RotatingKVCache,
        metaStates[position].prefix(PromptTensor.rotatingSettings)
          != layer.metaState.prefix(PromptTensor.rotatingSettings)
      {
        return false
      }
    }
    return true
  }
}
