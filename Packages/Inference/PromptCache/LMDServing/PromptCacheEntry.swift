//
//  PromptCacheEntry.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

/// SwiftLM serializes access to these arrays while the store reads or writes a snapshot.
public struct PromptCacheEntry {
  public static let visionPrefix = "vision.v1."

  public let tokens: [Int]
  public var states: [[MLXArray]]
  public let metaStates: [[String]]
  public let digest: String?
  public var checkpoints: [RecurrentCheckpoint] = []
  public var lostPositions: [Int] = []
  public var stateFormat: RecurrentStatePrecision = .fp32
  public var classes: [ObjectIdentifier] = []
  public internal(set) var blocks: [PromptCacheBlock] = []
  public var visionDelta: Int?
  public var reply: ReplyCheckpoint?
  public var features: MLXArray?
  public var nativeMTP: NativeMTPPromptState?

  public init(tokens: [Int], states: [[MLXArray]], metaStates: [[String]], digest: String?) {
    self.tokens = tokens
    self.states = states
    self.metaStates = metaStates
    self.digest = digest
  }
}

// MARK: - RecurrentCheckpoint

public struct RecurrentCheckpoint {
  public let position: Int
  public let layers: [Int: [MLXArray]]

  public init(position: Int, layers: [Int: [MLXArray]]) {
    self.position = position
    self.layers = layers
  }
}

// MARK: - Array snapshots

// MLX can overwrite live cache buffers during the next decoding step.
func detachedArray(_ array: MLXArray) -> MLXArray {
  array.ndim == 0 ? array : array[0...]
}
