//
//  Qwen4MoEConfiguration.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF

public struct Qwen4MoEConfiguration: Decodable, GGUFQwen4Dimensions {
  struct Rope: Decodable {
    let ropeTheta: Float
    let partialRotaryFactor: Float
  }

  public let hiddenSize: Int
  public let numHiddenLayers: Int
  public let layerTypes: [String]
  public let vocabSize: Int
  public let eosTokenId: Int
  public let rmsNormEps: Float
  public let tieWordEmbeddings: Bool
  let ropeParameters: Rope
  public let headDim: Int
  public let numAttentionHeads: Int
  public let numKeyValueHeads: Int
  public let indexerNHeads: Int
  let indexerKvHeads: Int
  public let indexerHeadDim: Int
  public let indexerBudget: Int
  public let indexerCompressRatio: Int
  public let linearNumKeyHeads: Int
  public let linearNumValueHeads: Int
  public let linearKeyHeadDim: Int
  public let linearValueHeadDim: Int
  public let linearConvKernelDim: Int
  let outputGateType: String
  public let hcCount: Int
  public let hcLowrank: Int
  public let numExperts: Int
  public let numExpertsPerTok: Int
  public let moeIntermediateSize: Int
  public let sharedExpertIntermediateSize: Int
  public let pleLayerIds: [Int]
  public let pleEmbedDim: Int
  public let pleConvKernelSize: Int
  public let ngramSize: Int
  let ngramVocabSizeBase: Int
  let headsPerNgram: Int
  let seed: UInt64?

  public var width: Int { hcCount * hiddenSize }
  var rotaryDim: Int { Int(Float(headDim) * ropeParameters.partialRotaryFactor) }

  // Text checkpoints store the decoder fields at the root. Vision checkpoints use text_config.
  private struct Checkpoint: Decodable {
    let text: Qwen4MoEConfiguration

    enum CodingKeys: String, CodingKey {
      case textConfig
    }

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      text =
        try fields.decodeIfPresent(Qwen4MoEConfiguration.self, forKey: .textConfig)
        ?? Qwen4MoEConfiguration(from: decoder)
    }
  }

  public static func decode(_ data: Data, using decoder: JSONDecoder) throws -> Self {
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let config = try decoder.decode(Checkpoint.self, from: data).text
    try config.validate()
    return config
  }

  private func validate() throws {
    let pair = 2
    func invalid(_ reason: String) -> DecodingError {
      .dataCorrupted(.init(codingPath: [], debugDescription: "Invalid Qwen4 MoE \(reason)."))
    }
    // MLX converts each shape dimension to Int32 before it allocates a tensor.
    let dimensions = [
      hiddenSize, numHiddenLayers, vocabSize, headDim, numAttentionHeads, numKeyValueHeads,
      indexerNHeads, indexerHeadDim, indexerBudget, indexerCompressRatio,
      linearNumKeyHeads, linearNumValueHeads, linearKeyHeadDim, linearValueHeadDim,
      linearConvKernelDim, hcCount, hcLowrank, numExperts, numExpertsPerTok,
      moeIntermediateSize, sharedExpertIntermediateSize, pleEmbedDim, pleConvKernelSize,
      ngramSize, ngramVocabSizeBase, headsPerNgram,
    ]
    guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }) else {
      throw invalid("tensor dimensions")
    }
    let rotation = Float(headDim) * ropeParameters.partialRotaryFactor
    guard let rotary = Int32(exactly: rotation.rounded(.towardZero)),
      rotary > 0, rotary.isMultiple(of: Int32(pair)), rotary <= min(headDim, indexerHeadDim),
      ropeParameters.ropeTheta.isFinite, ropeParameters.ropeTheta > 0,
      rmsNormEps.isFinite, rmsNormEps > 0
    else { throw invalid("rotary or normalization parameters") }
    guard (0..<vocabSize).contains(eosTokenId), layerTypes.count == numHiddenLayers,
      layerTypes.allSatisfy({ type in
        ["linear_attention", "full_attention", "indexed_attention"].contains(type)
      }),
      Set(pleLayerIds).count == pleLayerIds.count,
      pleLayerIds.allSatisfy({ index in
        index > 0 && index <= numHiddenLayers && layerTypes[index - 1] == "linear_attention"
      }),
      numAttentionHeads.isMultiple(of: numKeyValueHeads),
      linearNumValueHeads.isMultiple(of: linearNumKeyHeads),
      outputGateType == "sigmoid" || outputGateType == "silu",
      indexerKvHeads == 1, indexerBudget.isMultiple(of: indexerCompressRatio),
      numExpertsPerTok <= numExperts, ngramSize > 1, ngramVocabSizeBase > 1
    else { throw invalid("text dimensions or layer schedule") }

    func product(_ first: Int, _ second: Int) throws -> Int {
      let (size, overflow) = first.multipliedReportingOverflow(by: second)
      guard !overflow, size <= Int32.max else { throw invalid("projection dimensions") }
      return size
    }
    let ngramHeads = try product(ngramSize - 1, headsPerNgram)
    guard pleEmbedDim.isMultiple(of: ngramHeads) else { throw invalid("n-gram head count") }
    _ = try product(hcCount, hiddenSize)
    if !pleLayerIds.isEmpty {
      _ = try product(ngramSize, pleConvKernelSize - 1)
      let tables = try product(pleLayerIds.count, ngramHeads)
      // Each table needs a distinct prime row count starting at ngramVocabSizeBase.
      guard tables <= Int(Int32.max) - ngramVocabSizeBase + 1 else {
        throw invalid("n-gram table sizes")
      }
    }
    _ = try product(indexerNHeads + 1, indexerHeadDim)
    _ = try product(pair * numAttentionHeads, headDim)
    let keys = try product(linearNumKeyHeads, linearKeyHeadDim)
    let values = try product(linearNumValueHeads, linearValueHeadDim)
    guard pair * keys + values <= Int32.max, hcCount + hcLowrank <= Int32.max else {
      throw invalid("combined projection dimensions")
    }
  }
}
