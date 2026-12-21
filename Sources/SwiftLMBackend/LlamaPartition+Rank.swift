//
//  LlamaPartition+Rank.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "LlamaPartitionRank")

extension LlamaPartition {
  /// All requests on one worker share the same model and keep independent attention caches.
  public final class Rank {
    let partition: LlamaPartition
    let model: Decoder
    let digest: Data
    public let stopTokens: Set<Int32>
    public var contextLength: Int { model.config.maxPositionEmbeddings }
    public var vocabularySize: Int { model.config.vocabSize }

    public init(
      partition: LlamaPartition,
      configuration: Data,
      weights: [String: MLXArray],
      generationConfiguration: Data? = nil
    ) throws {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let metadata = try PartitionArchitecture.validatedConfiguration(
        configuration, preserving: JSONValue.self)
      let config = try decoder.decode(Configuration.self, from: metadata)
      try config.validate()
      guard partition.start >= 0, partition.start < partition.end,
        partition.end <= partition.layerCount, partition.layerCount == config.numHiddenLayers
      else {
        throw InvalidInput("Match the planned layer ranges to num_hidden_layers in config.json.")
      }
      let generation = try generationConfiguration.map { data in
        try decoder.decode(GenerationConfig.self, from: data)
      }
      stopTokens = generation?.eosTokenId?.ids ?? config.eosTokenId?.ids ?? []
      guard stopTokens.allSatisfy({ $0 >= 0 && $0 < config.vocabSize }) else {
        throw InvalidInput("The model declares a stop token outside its vocabulary.")
      }
      self.partition = partition
      digest = Data(SHA256.hash(data: configuration))
      model = try Decoder(
        config: config, configuration: metadata, weights: weights, partition: partition)
    }

    public func makeSession() -> Session {
      Session(rank: self)
    }

    /// The coordinator must verify that every rank cached the same prompt tokens.
    public func fork(_ source: Session, prefixLength: Int) throws -> Session {
      let result = try Session(rank: self, source: source, prefixLength: prefixLength)
      log.debug("cluster.prefix_copied length=\(prefixLength, privacy: .public)")
      return result
    }
  }

  private struct GenerationConfig: Decodable {
    let eosTokenId: StopTokens?
  }

  struct StopTokens: Decodable {
    let ids: Set<Int32>

    init(from decoder: Swift.Decoder) throws {
      let value = try JSONValue(from: decoder)
      if case .int(let number) = value, let id = Int32(exactly: number) {
        ids = [id]
      } else {
        ids = try decoder.singleValueContainer().decode(Set<Int32>.self)
      }
    }
  }

  struct Configuration: Decodable {
    struct Unsupported: Decodable {}

    struct Disabled: Decodable {
      init(from decoder: Swift.Decoder) throws {
        let value = try decoder.singleValueContainer()
        if try value.decode(Bool.self) {
          throw InvalidInput("Use full attention without MLP bias or traditional RoPE.")
        }
      }
    }

    let modelType: PartitionArchitecture
    let hiddenSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let intermediateSize: Int
    let vocabSize: Int
    let eosTokenId: StopTokens?
    let maxPositionEmbeddings: Int
    let rmsNormEps: Float
    let ropeTheta: Float
    let tieWordEmbeddings: Bool
    let hiddenAct: String?
    let attentionBias: JSONValue?
    let useSlidingWindow: Disabled?
    let mlpBias: Disabled?
    let ropeTraditional: Disabled?
    let ropeScaling: Unsupported?
    let ropeParameters: Unsupported?
    let headDim: Int?

    var headWidth: Int { headDim ?? hiddenSize / numAttentionHeads }
    var queryWidth: Int { numAttentionHeads * headWidth }

    func validate() throws {
      let qwen = modelType == .qwen2
      guard hiddenAct == "silu" || (qwen && hiddenAct == nil),
        attentionBias == nil || attentionBias == .bool(qwen),
        ropeScaling == nil, ropeParameters == nil
      else {
        throw InvalidInput(
          "Use SiLU, unscaled RoPE and full attention. Only Qwen2 requires Q/K/V biases.")
      }
      let dimensions = [
        hiddenSize, numAttentionHeads, numKeyValueHeads, intermediateSize, vocabSize,
        maxPositionEmbeddings,
      ]
      let rotaryPairSize = 2
      guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
        numAttentionHeads.isMultiple(of: numKeyValueHeads),
        headWidth.isMultiple(of: rotaryPairSize), rmsNormEps > 0, ropeTheta > 0
      else { throw InvalidInput("Check the model dimensions, rms_norm_eps and rope_theta.") }
      if modelType != .qwen3, modelType != .qwen35 {
        guard hiddenSize.isMultiple(of: numAttentionHeads),
          headWidth == hiddenSize / numAttentionHeads
        else { throw InvalidInput("Check the Llama or Qwen2 attention dimensions.") }
      }
    }
  }
}
