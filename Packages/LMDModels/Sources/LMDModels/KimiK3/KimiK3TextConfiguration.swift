//
//  KimiK3TextConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon

enum KimiK3Dimensions {
  static let routingEpsilon: Float = 1e-20
  static let projectionEpsilon: Float = 1e-6
  static let defaultContext = 1_048_576
  static let normEpsilon: Float = 1e-5
  static let defaultFanout = 16
  static let matrixRank = 2
  static let tensorRank = 3
  static let penultimateAxis = -2
  static let sequenceAxis = 2
  static let channelAxis = 3
  static let groupTopK = 2
  static let projections = 3
  static let valueIndex = 2
}

// MARK: - KimiK3Flag

enum KimiK3Flag: Decodable {
  case disabled
  case enabled

  init(from decoder: any Decoder) throws {
    self = try decoder.singleValueContainer().decode(Bool.self) ? .enabled : .disabled
  }
}

// MARK: - KimiK3TextConfiguration

struct KimiK3TextConfiguration: Decodable {
  private struct Schedule: Decodable {
    let recurrent: [Int]
    let attention: [Int]?

    enum CodingKeys: String, CodingKey {
      case recurrent = "kda_layers"
      case attention = "full_attn_layers"
    }
  }

  let vocabulary: Int
  let hidden: Int
  let layers: Int
  let intermediate: Int
  let maximumContext: Int
  let epsilon: Float
  let tied: Bool
  let activationBeta: Float
  let activationLinearBeta: Float?
  let residualBlockSize: Int?
  let recurrentLayers: Set<Int>
  let delta: KimiK3DeltaConfiguration
  let latent: KimiK3MLAConfiguration
  let expertLayout: KimiK3ExpertConfiguration.Layout?
  let sparseIndexer: KimiK31IndexerConfiguration?

  enum CodingKeys: String, CodingKey {
    case text = "text_config"
    case vocabulary = "vocab_size"
    case hidden = "hidden_size"
    case layers = "num_hidden_layers"
    case intermediate = "intermediate_size"
    case maximumContext = "max_position_embeddings"
    case epsilon = "rms_norm_eps"
    case tied = "tie_word_embeddings"
    case activation = "hidden_act"
    case activationBeta = "activation_situ_beta"
    case activationLinearBeta = "activation_situ_linear_beta"
    case residualBlockSize = "attn_res_block_size"
    case linearAttention = "linear_attn_config"
    case sparseAttention = "dsa_config"
    case quantization
    case quantizationConfig = "quantization_config"
  }

  init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    try Self.checkQuantization(decoder, values: values)

    if values.contains(.text) {
      self = try values.decode(Self.self, forKey: .text)
      return
    }
    vocabulary = try values.decode(Int.self, forKey: .vocabulary)
    hidden = try values.decode(Int.self, forKey: .hidden)
    layers = try values.decode(Int.self, forKey: .layers)
    intermediate = try values.decode(Int.self, forKey: .intermediate)
    maximumContext =
      try values.decodeIfPresent(Int.self, forKey: .maximumContext)
      ?? KimiK3Dimensions.defaultContext
    epsilon =
      try values.decodeIfPresent(Float.self, forKey: .epsilon) ?? KimiK3Dimensions.normEpsilon
    tied = try values.decodeIfPresent(Bool.self, forKey: .tied) ?? false
    activationBeta = try values.decodeIfPresent(Float.self, forKey: .activationBeta) ?? 1
    activationLinearBeta = try values.decodeIfPresent(Float.self, forKey: .activationLinearBeta)
    residualBlockSize = try values.decodeIfPresent(Int.self, forKey: .residualBlockSize)
    let activation = try values.decodeIfPresent(String.self, forKey: .activation) ?? "situ"
    guard vocabulary > 0, hidden > 0, layers > 0, intermediate > 0,
      maximumContext > 0, maximumContext <= Int32.max,
      epsilon.isFinite, epsilon > 0, activation == "situ", activationBeta.isFinite,
      activationBeta > 0, activationLinearBeta.map({ $0.isFinite && $0 > 0 }) ?? true,
      (residualBlockSize ?? 1) > 0
    else { throw ModelFactoryError.invalidConfiguration("Check the Kimi K3 text configuration.") }
    delta = try values.decode(KimiK3DeltaConfiguration.self, forKey: .linearAttention)
    latent = try KimiK3MLAConfiguration(from: decoder)
    expertLayout = try KimiK3ExpertConfiguration(from: decoder).layout(layerCount: layers)
    let schedule = try values.decode(Schedule.self, forKey: .linearAttention)
    let recurrent = Set(schedule.recurrent)
    let allLayers = 1...layers
    guard recurrent.count == schedule.recurrent.count,
      recurrent.allSatisfy(allLayers.contains)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Kimi K3 needs unique one-based KDA layer numbers.")
    }
    if let attention = schedule.attention {
      let full = Set(attention)
      guard full.count == attention.count, full.allSatisfy(allLayers.contains),
        full.isDisjoint(with: recurrent), full.count + recurrent.count == layers
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Kimi K3 attention schedules must cover every layer.")
      }
    }
    recurrentLayers = recurrent
    sparseIndexer = try values.decodeIfPresent(
      KimiK31IndexerConfiguration.self, forKey: .sparseAttention)
    if let sparseIndexer {
      try sparseIndexer.validate(queryRank: latent.qRank)
      let selected = Set(sparseIndexer.layers)
      guard !selected.isEmpty, selected.count == sparseIndexer.layers.count,
        selected.allSatisfy(allLayers.contains), selected.isDisjoint(with: recurrent)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Kimi K3.1 indexed layers must be unique one-based full attention layers.")
      }
    }
  }
  private static func checkQuantization(
    _ decoder: any Decoder, values: KeyedDecodingContainer<CodingKeys>
  ) throws {
    let unsupportedQuantization: [CodingKeys] =
      decoder.codingPath.isEmpty ? [.quantizationConfig] : [.quantization, .quantizationConfig]
    for field in unsupportedQuantization where values.contains(field) {
      guard try values.decodeNil(forKey: field) else {
        throw ModelFactoryError.invalidConfiguration(
          "Put MLX affine settings in the root quantization field.")
      }
    }
  }
}
