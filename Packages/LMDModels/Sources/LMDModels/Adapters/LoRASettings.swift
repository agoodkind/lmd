//
//  LoRASettings.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon

private enum LoRASettings: String, CodingKey {
  case alphaPattern = "alpha_pattern"
  case bias
  case defaultRank = "r"
  case excludeModules = "exclude_modules"
  case fineTuneType = "fine_tune_type"
  case loraAlpha = "lora_alpha"
  case loraDropout = "lora_dropout"
  case loraParameters = "lora_parameters"
  case numLayers = "num_layers"
  case peftType = "peft_type"
  case rankPattern = "rank_pattern"
  case targetModules = "target_modules"
  case useRankStabilization = "use_rslora"
}

// MARK: - LocalLoRAAdapter

extension LocalLoRAAdapter {
  struct Settings: Decodable {
    struct Native: Decodable {
      let scale: Float
      let rank: Int?
      let keys: [String]?
      let dropout: Float?
    }

    let targetModules: [String]?
    let excludeModules: [String]?
    let numLayers: Int?
    let loraParameters: Native?

    private let peftType: String?
    private let fineTuneType: String?
    private let loraAlpha: Float?
    private let loraDropout: Float?
    private let defaultRank: Int?
    private let useRankStabilization: Bool
    private let alphaPattern: [String: Float]?
    private let rankPattern: [String: Int]?
    private let bias: String?

    var peft: Bool { peftType != nil }
    var stem: String { peft ? "adapter_model" : "adapters" }

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: LoRASettings.self)
      peftType = try fields.decodeIfPresent(String.self, forKey: .peftType)
      targetModules = try fields.decodeIfPresent([String].self, forKey: .targetModules)
      excludeModules = try fields.decodeIfPresent([String].self, forKey: .excludeModules)
      fineTuneType = try fields.decodeIfPresent(String.self, forKey: .fineTuneType)
      numLayers = try fields.decodeIfPresent(Int.self, forKey: .numLayers)
      loraParameters = try fields.decodeIfPresent(Native.self, forKey: .loraParameters)
      loraAlpha = try fields.decodeIfPresent(Float.self, forKey: .loraAlpha)
      loraDropout = try fields.decodeIfPresent(Float.self, forKey: .loraDropout)
      defaultRank = try fields.decodeIfPresent(Int.self, forKey: .defaultRank)
      useRankStabilization =
        try fields.decodeIfPresent(Bool.self, forKey: .useRankStabilization) ?? false
      alphaPattern = try fields.decodeIfPresent([String: Float].self, forKey: .alphaPattern)
      rankPattern = try fields.decodeIfPresent([String: Int].self, forKey: .rankPattern)
      bias = try fields.decodeIfPresent(String.self, forKey: .bias)
    }

    static func read(_ data: Data) throws -> Self {
      let decoder = JSONDecoder()
      let settings = try decoder.decode(Self.self, from: data)
      let fields = try decoder.decode([String: MLXLMCommon.JSONValue].self, from: data)
      try validateOptions(fields)
      guard settings.bias == nil || settings.bias == "none" else {
        throw Failure("Use LoRA without trained biases.")
      }
      if settings.peft {
        try settings.validatePEFT()
      } else {
        try settings.validateNative()
      }
      return settings
    }

    private static func validateOptions(_ fields: [String: MLXLMCommon.JSONValue]) throws {
      for key in [
        "use_dora", "modules_to_save", "trainable_token_indices", "target_parameters",
        "layer_replication", "use_qalora", "alora_invocation_tokens", "arrow_config",
        "lora_bias", "fan_in_fan_out", "loftq_config",
      ] {
        switch fields[key] {
        case nil, .null, .bool(false), .int(0), .double(0):
          continue
        case .object(let options) where options.isEmpty:
          continue
        case .array(let options) where options.isEmpty:
          continue
        default:
          throw Failure("This adapter requires unsupported LoRA option \(key).")
        }
      }
      if case .string(let mode) = fields["init_lora_weights"],
        ["pissa", "olora", "corda"].contains(where: { mode.lowercased().hasPrefix($0) })
      {
        throw Failure("Convert the residual adapter to plain LoRA first.")
      }
    }

    private func validatePEFT() throws {
      for selectors in [targetModules, excludeModules].compactMap(\.self) {
        guard Set(selectors).count == selectors.count,
          selectors.allSatisfy({ selector in
            selector.components(separatedBy: ".").allSatisfy { component in
              !component.isEmpty && component.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" }
            }
          })
        else { throw Failure("Use distinct literal PEFT projection names or dotted suffixes.") }
      }
      guard targetModules?.isEmpty != true, fineTuneType == nil else {
        throw Failure("Use an unambiguous PEFT configuration with nonempty targets.")
      }
      guard peftType?.uppercased() == "LORA", loraParameters == nil,
        let defaultRank, defaultRank > 0, let loraAlpha, loraAlpha.isFinite,
        (0..<1).contains(loraDropout ?? 0)
      else { throw Failure("Check the PEFT LoRA type, rank, alpha and dropout.") }
    }

    private func validateNative() throws {
      guard targetModules == nil, excludeModules == nil,
        fineTuneType == nil || fineTuneType == "lora",
        let parameters = loraParameters, parameters.scale.isFinite,
        (parameters.rank ?? 1) > 0, (0..<1).contains(parameters.dropout ?? 0),
        (numLayers ?? -1) == -1 || (numLayers ?? 0) > 0
      else { throw Failure("Check the MLX LoRA type, layer count, rank and scale.") }
    }

    func scale(for path: String, rank: Int) throws -> Float {
      if let native = loraParameters {
        guard native.rank == nil || native.rank == rank else {
          throw Failure("The MLX LoRA rank does not match \(path).")
        }
        return native.scale
      }
      guard try (override(rankPattern, for: path) ?? defaultRank) == rank,
        let alpha = try override(alphaPattern, for: path) ?? loraAlpha
      else { throw Failure("The PEFT rank or scale does not match \(path).") }
      let value = alpha / (useRankStabilization ? Float(rank).squareRoot() : Float(rank))
      guard value.isFinite else { throw Failure("Use a finite LoRA scale for \(path).") }
      return value
    }

    private func override<Value>(_ pattern: [String: Value]?, for path: String) throws -> Value? {
      guard let pattern, !pattern.isEmpty else { return nil }
      let matches = pattern.keys.filter { path == $0 || path.hasSuffix("." + $0) }
      guard matches.count <= 1,
        pattern.keys.allSatisfy({ key in
          !key.isEmpty && key.allSatisfy { $0.isLetter || $0.isNumber || "._".contains($0) }
        })
      else { throw Failure("Use unambiguous, literal layer suffixes in LoRA patterns.") }
      return matches.first.flatMap { pattern[$0] }
    }
  }
}
