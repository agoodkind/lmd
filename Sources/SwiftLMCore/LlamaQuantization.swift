//
//  LlamaQuantization.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "LlamaQuantization")

// MARK: - PartitionArchitecture

public enum PartitionArchitecture: String, Decodable, Sendable {
  case llama
  case qwen2
  case qwen3
  case qwen35 = "qwen3_5_text"

  private struct Family: Decodable {
    let modelType: String
  }

  /// Normalize the text settings and module paths before partitioning.
  /// The worker hashes the original configuration bytes for checkpoint identity.
  public static func validatedConfiguration<Field: Codable>(
    _ data: Data, preserving _: Field.Type
  ) throws -> Data {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let type = try decoder.decode(Family.self, from: data).modelType
    if type == "qwen3_5" || type == qwen35.rawValue {
      return try Qwen35PartitionConfiguration.normalize(data, preserving: Field.self)
    }
    guard let architecture = Self(rawValue: type) else {
      throw Invalid("Select a supported partition architecture.")
    }
    guard architecture == .qwen3 else { return data }
    let config = try decoder.decode(Qwen3.self, from: data)
    try config.validate()
    // Preserve the original key spelling, including layer paths in per-layer quantization.
    let raw = JSONDecoder()
    var fields = try raw.decode([String: Field?].self, from: data)
    let defaults = Data(
      """
      {"rope_theta":1000000,"max_position_embeddings":32768,
       "hidden_act":"silu","tie_word_embeddings":false}
      """.utf8)
    let settings = try raw.decode([String: Field].self, from: defaults)
    var changed = false
    for (key, value) in settings where fields[key].flatMap(\.self) == nil {
      fields[key] = value
      changed = true
    }
    guard changed else { return data }
    return try JSONEncoder().encode(fields)
  }

  private struct Qwen3: Decodable {
    let architectures: [String]?
    let layerTypes: [String]?
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let vocabSize: Int
    let partialRotaryFactor: Float?
    let numExperts: Int?
    let numExpertsPerTok: Int?
    let moeIntermediateSize: Int?
    let hiddenAct: String?
    let attentionBias: Disabled?
    let mlpBias: Disabled?
    let useSlidingWindow: Disabled?
    let ropeTraditional: Disabled?
    let ropeScaling: Unsupported?
    let ropeParameters: Unsupported?

    func validate() throws {
      guard architectures == nil || architectures == ["Qwen3ForCausalLM"],
        numExperts == nil, numExpertsPerTok == nil, moeIntermediateSize == nil,
        hiddenAct == nil || hiddenAct == "silu", ropeScaling == nil, ropeParameters == nil,
        partialRotaryFactor == nil || partialRotaryFactor == 1
      else { throw Invalid("Use a dense Qwen3 language model with SiLU and unscaled RoPE.") }
      if let layerTypes {
        guard layerTypes.count == numHiddenLayers, layerTypes.allSatisfy({ $0 == "full_attention" })
        else { throw Invalid("Provide one full_attention entry per Qwen3 layer.") }
      }
      let dimensions = [
        numHiddenLayers, numAttentionHeads, numKeyValueHeads, headDim, hiddenSize,
        intermediateSize, vocabSize,
      ]
      let rotaryPair = 2
      guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
        numAttentionHeads.isMultiple(of: numKeyValueHeads), headDim.isMultiple(of: rotaryPair),
        numAttentionHeads <= Int(Int32.max) / headDim
      else { throw Invalid("Check the Qwen3 layer and attention dimensions.") }
    }
  }

  private struct Unsupported: Decodable {}

  private struct Disabled: Decodable {
    init(from decoder: Decoder) throws {
      let value = try decoder.singleValueContainer()
      if try value.decode(Bool.self) {
        throw Invalid("Use full Qwen3 attention without projection biases or traditional RoPE.")
      }
    }
  }

  private struct Invalid: LocalizedError {
    let errorDescription: String?

    init(_ message: String) { errorDescription = message }
  }

  /// Qwen2 adds one bias per output channel before the rotary position transform.
  public func requiresBias(for path: String) -> Bool {
    guard self == .qwen2 else { return false }
    return path.hasSuffix(".self_attn.q_proj") || path.hasSuffix(".self_attn.k_proj")
      || path.hasSuffix(".self_attn.v_proj")
  }
}

// MARK: - LlamaQuantization

public struct LlamaQuantization: Sendable {
  private enum Group: Int {
    case small = 32
    case medium = 64
    case large = 128
  }

  private enum Precision: Int {
    case two = 2
    case three = 3
    case four = 4
    case five = 5
    case six = 6
    case eight = 8
  }

  public struct Affine: Decodable, Equatable, Sendable {
    public let groupSize: Int
    public let bits: Int

    private enum CodingKeys: String, CodingKey {
      case bits
      case groupSize = "group_size"
      case mode
      case quantMethod = "quant_method"
      case quantizationMode = "quantization_mode"
    }

    public init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      groupSize = try fields.decode(Int.self, forKey: .groupSize)
      bits = try fields.decode(Int.self, forKey: .bits)
      guard Group(rawValue: groupSize) != nil, Precision(rawValue: bits) != nil else {
        throw Invalid("Use affine groups of 32, 64 or 128 weights and 2, 3, 4, 5, 6 or 8 bits.")
      }
      for key in [CodingKeys.mode, .quantizationMode, .quantMethod] {
        guard let value = try fields.decodeIfPresent(String.self, forKey: key) else { continue }
        guard value == "affine" || (key == .quantMethod && value == "mlx") else {
          throw Invalid("Use MLX affine quantization for distributed inference.")
        }
      }
    }
  }

  private struct Invalid: LocalizedError {
    let errorDescription: String?

    init(_ message: String) { errorDescription = message }
  }

  private struct Key: CodingKey {
    let stringValue: String
    let intValue: Int? = nil

    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { self.init(stringValue: String(intValue)) }
  }

  private struct Settings: Decodable, Equatable, Sendable {
    let global: Affine
    var overrides: [String: Affine] = [:]
    var dense: Set<String> = []

    init(from decoder: Decoder) throws {
      global = try Affine(from: decoder)
      let fields = try decoder.container(keyedBy: Key.self)
      let options = [
        "bits", "group_size", "mode", "quant_method", "quantization_mode", "linear_class",
      ]
      for key in fields.allKeys where !options.contains(key.stringValue) {
        let path = key.stringValue
        guard !path.isEmpty, !path.hasSuffix(".weight") else {
          throw Invalid("Specify quantization overrides by module path without the .weight suffix.")
        }
        do {
          if try !fields.decode(Bool.self, forKey: key) { dense.insert(path) }
        } catch DecodingError.typeMismatch {
          overrides[path] = try fields.decode(Affine.self, forKey: key)
          continue
        }
      }
    }
  }

  private struct Configuration: Decodable {
    let quantization: Settings?
    let quantizationConfig: Settings?

    enum CodingKeys: String, CodingKey {
      case quantization
      case quantizationConfig = "quantization_config"
    }
  }

  private let metadata: Settings?

  public init(configuration: Data) throws {
    // Preserve underscores in module paths, including model.embed_tokens.
    let config = try JSONDecoder().decode(Configuration.self, from: configuration)
    if let primary = config.quantization, let alternate = config.quantizationConfig,
      primary != alternate
    {
      throw Invalid("The quantization and quantization_config settings disagree.")
    }
    metadata = config.quantization ?? config.quantizationConfig
    if let metadata {
      log.debug(
        "cluster.affine_configured bits=\(metadata.global.bits, privacy: .public) group_size=\(metadata.global.groupSize, privacy: .public)"
      )
    }
  }

  /// Apply these settings to packed weights. Floating-point matrices can stay dense.
  public func settings(for path: String) -> Affine? {
    guard let metadata, !metadata.dense.contains(path) else { return nil }
    return metadata.overrides[path] ?? metadata.global
  }
}
