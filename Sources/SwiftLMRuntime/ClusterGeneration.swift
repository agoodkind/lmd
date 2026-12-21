//
//  ClusterGeneration.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger

private let log = AppLogger.logger(category: "ClusterGeneration")

public struct ClusterGeneration: Sendable {
  private let maximum: Int
  private let contextLength: Int
  private let vocabularySize: Int
  private let stopTokens: Set<Int32>

  public private(set) var input: [Int32]
  public private(set) var position = 0
  public private(set) var generatedTokens: [Int32] = []
  public private(set) var stopToken: Int32?

  public init(
    prompt: [Int32],
    maximum: Int,
    contextLength: Int,
    vocabularySize: Int,
    stopTokens: Set<Int32>,
    cachedTokens: Int = 0
  ) throws {
    guard maximum > 0, !prompt.isEmpty, prompt.count <= contextLength else {
      throw LayerPartitionRequest.PlanningError.invalid(
        "Provide a positive max-tokens and a prompt that fits the model context.")
    }
    guard stopTokens.allSatisfy({ $0 >= 0 && $0 < vocabularySize }),
      prompt.allSatisfy({ $0 >= 0 && $0 < vocabularySize })
    else {
      throw LayerPartitionRequest.PlanningError.invalid(
        "Use prompt and stop token IDs from the model vocabulary.")
    }
    guard prompt.indices.contains(cachedTokens) else {
      throw LayerPartitionRequest.PlanningError.invalid(
        "The prefix must leave at least one prompt token to process.")
    }
    self.input = Array(prompt.dropFirst(cachedTokens))
    self.position = cachedTokens
    self.maximum = maximum
    self.contextLength = contextLength
    self.vocabularySize = vocabularySize
    self.stopTokens = stopTokens
  }

  public mutating func accept(_ token: Int32) throws {
    guard !input.isEmpty, token >= 0, token < vocabularySize else {
      throw LayerPartitionRequest.PlanningError.invalid("Unexpected token from the final worker.")
    }
    position += input.count
    input = []
    if stopTokens.contains(token) {
      stopToken = token
      log.debug("cluster.stop_matched")
      return
    }
    generatedTokens.append(token)
    if generatedTokens.count < maximum, position < contextLength {
      input = [token]
    }
  }
}
