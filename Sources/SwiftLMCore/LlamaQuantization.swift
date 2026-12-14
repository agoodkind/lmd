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
