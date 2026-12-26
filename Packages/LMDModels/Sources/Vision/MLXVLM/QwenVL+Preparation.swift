//
//  QwenVL+Preparation.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon

/// Each prompt has its own visual tokens and rotary position adjustment.
public protocol BatchedVisionDecoder: VLMModel {
  var visionTokenIDs: Set<Int> { get }
  var visionDeltaKey: LMOutput.Key<MLXArray> { get }
}

// MARK: - Qwen25VL

extension Qwen25VL: BatchedVisionDecoder {
  public var visionTokenIDs: Set<Int> {
    [config.baseConfiguration.imageTokenId, config.baseConfiguration.videoTokenId]
  }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try QwenVL.newCache(self, parameters: parameters)
  }
}

// MARK: - Qwen3VL

extension Qwen3VL: BatchedVisionDecoder {
  public var visionTokenIDs: Set<Int> { [config.imageTokenIndex, config.videoTokenIndex] }

  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try QwenVL.newCache(self, parameters: parameters)
  }
}

// MARK: - QwenVL

extension QwenVL {
  static func newCache(_ model: any KVCacheDimensionProvider, parameters: GenerateParameters?)
    throws -> [KVCache]
  {
    let start = model.kvCacheStart
    return try model.kvHeads.map { heads -> KVCache in
      if let format = parameters?.attentionFormat {
        return try format.denseLayer(heads: heads, start: start, parameters: parameters)
      }
      return try makeAttentionKVCache(parameters: parameters, start: start)
    }
  }
}

// MARK: - Qwen4VisionProcessor

public protocol Qwen4VisionProcessor: UserInputProcessor {
  func validate(in directory: URL) throws
}

// MARK: - Qwen4MoE

extension Qwen4MoE: VLMProcessorConfiguring {
  public func configuredProcessor(
    _ processor: any UserInputProcessor,
    in directory: URL,
    tokenizerDirectory _: URL
  ) throws -> any UserInputProcessor {
    guard let input = processor as? any Qwen4VisionProcessor else {
      throw VLMError.processing("Select the Qwen4 vision processor.")
    }
    try input.validate(in: directory)
    return input
  }
}
