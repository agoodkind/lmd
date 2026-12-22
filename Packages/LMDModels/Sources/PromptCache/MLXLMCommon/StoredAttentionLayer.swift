//
//  StoredAttentionLayer.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLX

public typealias AttentionCacheFormat = LMDWeights.AttentionCacheFormat

public protocol StoredAttentionLayer: KVCacheAttentionProtocol {
  var format: AttentionCacheFormat { get }

  init(kvHeads: Int, headDim: Int) throws
  func updateAndAttend(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    scale: Float,
    rows: MLXArray
  ) -> MLXArray
}

// MARK: - AttentionCacheFormat

extension AttentionCacheFormat {
  private static let defaultGroupSize = 64

  package func makeLayer(kvHeads: Int, headDim: Int) throws -> any StoredAttentionLayer {
    guard
      let type = KVCacheTypeRegistry.shared.type(named: serializedName)
        as? any StoredAttentionLayer.Type
    else {
      throw KVCacheError(
        message: "Register the \(rawValue) attention cache before creating layers."
      )
    }
    return try type.init(kvHeads: kvHeads, headDim: headDim)
  }

  package func denseLayer(
    heads: Int,
    start: KVCacheStart,
    parameters: GenerateParameters?
  ) throws -> any StoredAttentionLayer {
    try validate(parameters)
    guard self != .nvfp4, case .compressed(let width) = start else {
      throw KVCacheError(
        message: "Select BF16 or INT8 for full attention in Qwen2, Qwen3 or Qwen3.5."
      )
    }
    return try makeLayer(kvHeads: heads, headDim: width)
  }

  package func validate(_ parameters: GenerateParameters?) throws {
    guard let parameters else { return }
    guard parameters.maxKVSize == nil, parameters.kvCache == nil,
      parameters.kvScheme == nil, parameters.kvBits == nil,
      parameters.kvGroupSize == Self.defaultGroupSize, parameters.quantizedKVStart == 0
    else {
      throw KVCacheError(
        message:
          "Use one attention format without a rotating window or another cache configuration."
      )
    }
  }
}

// MARK: - KVCachePlan

extension KVCachePlan {
  func validateLayerFormats(_ cache: [KVCache]) throws {
    if let attentionFormat {
      let attention = cache.filter { !($0 is ArraysCache) }
      let pairSize = 2
      guard !attention.isEmpty,
        attention.allSatisfy({ layer in
          if let pair = layer as? CacheList {
            return pair.children.count == pairSize && type(of: pair[1]) == KVCacheSimple.self
              && (pair[0] as? any StoredAttentionLayer)?.format == attentionFormat
          }
          return (layer as? any StoredAttentionLayer)?.format == attentionFormat
        })
      else {
        throw KVCacheError(message: "The requested attention format differs from the model cache.")
      }
    }
    try recurrentState.validateRecurrentLayers(cache)
  }
}
