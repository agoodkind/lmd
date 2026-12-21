//
//  PromptSnapshot.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLX
import MLXLMCommon

public protocol PromptLayerFormat {
  init?(_ layer: KVCache)
  func accepts(_ state: [MLXArray], metadata: [String], length: Int) -> Bool
}

// MARK: - PromptSnapshot

public enum PromptSnapshot {
  private static let featureRank = 3
  private static let widthAxis = 2
  public static let turboTokenTensors = TurboQuantSnapshot.packedCount

  public static func acceptsTurbo(
    _ state: [MLXArray],
    metadata: [String],
    layer: TurboQuantKVCache,
    length: Int
  ) -> Bool {
    let widthIndex = 5
    let formatIndex = 4
    let tensorRank = 4
    guard let first = state.first, first.ndim == tensorRank, first.dim(1) > 0,
      metadata.count == widthIndex + 1, metadata[0] == String(length),
      metadata[1...formatIndex] == layer.metaState[1...formatIndex],
      let width = Int(metadata[widthIndex])
    else { return false }
    return TurboQuantSnapshot.acceptsPacked(
      state,
      shape: [1, first.dim(1), length],
      width: width,
      keyBits: layer.keyBits,
      valueBits: layer.valueBits)
  }

  public static func prepare<Format: PromptLayerFormat>(
    _ layers: [KVCache], length: Int, features: MLXArray?, digest: String?, format: Format.Type
  ) -> [KVCache]? {
    if let features {
      guard features.ndim == featureRank, features.dim(0) == 1, features.dim(1) == length,
        [.float16, .bfloat16, .float32].contains(features.dtype),
        digest?.hasPrefix("dflash2:\(features.dim(widthAxis)):") == true
      else { return nil }
    } else if digest?.hasPrefix("dflash2:") == true {
      return nil
    }
    var snapshot = layers
    for (index, layer) in layers.enumerated()
    where layer is TurboQuantKVCache || layer is QuantizedKVCache || layer is StoredAttentionCache {
      guard let encoding = format.init(layer), layer.offset >= length else { return nil }
      // Decoding can append tokens before SwiftLM saves the prompt.
      let prefix = layer.copy()
      prefix.trim(layer.offset - length)
      (prefix as? TurboQuantKVCache)?.compressRawCache()
      guard encoding.accepts(prefix.state, metadata: prefix.metaState, length: length) else {
        return nil
      }
      snapshot[index] = prefix
    }
    return snapshot
  }
}
