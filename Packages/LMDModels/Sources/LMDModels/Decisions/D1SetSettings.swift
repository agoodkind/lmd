//
//  D1SetSettings.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXDecisions
import MLXLMCommon

/// D1 scores a group of questions together. Each question has one answer.
struct D1SetSettings: Decodable, Sendable {
  let groupSize: Int
  let scheme: Int
  let imagePixels: Int

  private enum Keys: String, CodingKey {
    case mode = "d1_attention"
    case size = "d1_set_size"
    case codes = "d1_codes"
    case prompt = "d1_prompt"
    case pixels = "d1_vision_max_pixels"
    case edges = "d1_box_edges"
    case numbers = "d1_numbers"
    case tied = "tie_word_embeddings"
    case text = "text_config"
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: Keys.self)
    let defaultGroupSize = 4
    let maximumGroupSize = 128
    let defaultPixels = 1_048_576
    let lastVariant = 2
    let variants = 1...lastVariant
    let minimumGroupSize = 2
    groupSize = try values.decodeIfPresent(Int.self, forKey: .size) ?? defaultGroupSize
    scheme = try values.decodeIfPresent(Int.self, forKey: .codes) ?? 1
    imagePixels = try values.decodeIfPresent(Int.self, forKey: .pixels) ?? defaultPixels
    let mode = try values.decodeIfPresent(String.self, forKey: .mode)
    let prompt = try values.decodeIfPresent(Int.self, forKey: .prompt) ?? 1
    let edges = try values.decodeIfPresent(String.self, forKey: .edges) ?? "median"
    _ = try values.decodeIfPresent(Bool.self, forKey: .numbers)
    guard mode == "set", (minimumGroupSize...maximumGroupSize).contains(groupSize),
      variants.contains(scheme),
      variants.contains(prompt), ["median", "interp"].contains(edges), imagePixels > 0
    else {
      throw DecisionError.unsupportedModel(
        "Check the D1 set attention, group, code and image settings.")
    }
    let text = try values.decode(LFM3Configuration.self, forKey: .text)
    let tied = try values.decodeIfPresent(Bool.self, forKey: .tied) ?? true
    guard tied, text.tieWordEmbeddings, text.modelType == "lfm3",
      text.layerTypes.contains(.fullAttention)
    else {
      throw DecisionError.unsupportedModel("D1 requires tied LFM3 embeddings and full attention.")
    }
  }
}

// MARK: - D1Calibration

struct D1Calibration: Decodable, Sendable {
  let temperatures: [String: Double]
  let fallback: Double

  private enum Keys: String, CodingKey {
    case temperatures
    case fallback = "default"
  }

  init() {
    temperatures = [:]
    fallback = 1
  }

  init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: Keys.self)
    temperatures = try fields.decode([String: Double].self, forKey: .temperatures)
    fallback = try fields.decodeIfPresent(Double.self, forKey: .fallback) ?? 1
    guard fallback.isFinite, fallback > 0, temperatures.values.allSatisfy({ $0.isFinite && $0 > 0 })
    else { throw DecisionError.unsupportedModel("D1 temperatures must be finite and positive.") }
  }

  static func load(directory: URL) throws -> Self {
    let file = directory.appendingPathComponent("calibration.json")
    guard FileManager.default.fileExists(atPath: file.path) else { return Self() }
    return try JSONDecoder().decode(Self.self, from: Data(contentsOf: file))
  }

  func temperature(for question: DecisionQuestion) -> Double {
    let bucket: String
    let small = 3
    let medium = 8
    let large = 26
    switch question.criteria {
    case .bool: bucket = "noul"
    case .score(let levels): bucket = "score:\(levels.count)"
    case .choice(let choices):
      switch choices.count {
      case ...small: bucket = "choice:small"
      case ...medium: bucket = "choice:mid"
      case ...large: bucket = "choice:large"
      default: bucket = "choice:inventory"
      }
    }
    return temperatures[bucket] ?? fallback
  }
}
