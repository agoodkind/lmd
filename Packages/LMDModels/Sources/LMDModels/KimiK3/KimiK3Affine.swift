//
//  KimiK3Affine.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon

enum KimiK3Affine {
  static let smallestGroup = 32
  static let standardGroup = 64
  static let largestGroup = 128
  static let groups = [smallestGroup, standardGroup, largestGroup]
  static let minimumBits = 2
  static let maximumBits = 6
  static let supportedBits = Set(minimumBits...maximumBits).union([UInt8.bitWidth])

  typealias Settings = BaseConfiguration.PerLayerQuantization
  typealias Quantization = BaseConfiguration.Quantization

  static func validate(_ metadata: Settings) throws {
    if let fallback = metadata.quantization { try validate(fallback, at: "quantization") }
    for (name, option) in metadata.perLayerQuantization {
      if case .quantize(let config) = option { try validate(config, at: name) }
    }
  }

  private static func validate(_ config: Quantization, at name: String) throws {
    guard config.mode == .affine, KimiK3Affine.groups.contains(config.groupSize),
      KimiK3Affine.supportedBits.contains(config.bits)
    else { throw invalid(name) }
  }

  static func canonicalSettings(
    parameters: [(
      String,
      MLXArray
    )],
    source: [String: MLXArray],
    weights: [String: MLXArray],
    metadata: Settings?
  ) throws -> Settings? {
    var mapped = [String: BaseConfiguration.QuantizationOption]()
    for (name, tensor) in parameters {
      guard let weight = weights[name] else { throw invalid(name) }
      if weight.dtype.isFloatingPoint {
        guard weight.shape == tensor.shape else { throw invalid(name) }
        continue
      }
      guard let metadata, name.hasSuffix(".weight"), !name.hasSuffix("_res_proj.weight"),
        tensor.ndim >= KimiK3Dimensions.matrixRank, weight.dtype == .uint32
      else { throw invalid(name) }
      let module = String(name.dropLast(".weight".count))
      let originals = sourceModules(module, source: source, experts: tensor.dim(0))
      guard let sourceModule = originals.first,
        let config = metadata.quantization(layer: sourceModule),
        originals.allSatisfy({ path in
          guard let other = metadata.quantization(layer: path) else { return false }
          return other.mode == config.mode && other.groupSize == config.groupSize
            && other.bits == config.bits
        })
      else { throw invalid(name) }
      try validatePacked(
        weight, denseShape: tensor.shape, weights: weights, module: module, config: config)
      mapped[module] = .quantize(config)
    }
    return metadata.map { _ in Settings(perLayerQuantization: mapped) }
  }

  private static func sourceModules(
    _ module: String, source: [String: MLXArray], experts: Int
  ) -> [String] {
    if source[module + ".weight"] != nil { return [module] }
    guard let separator = module.lastIndex(of: ".") else { return [module] }
    let root = String(module[...separator])
    let leaf = String(module[module.index(after: separator)...])
    switch leaf {
    case "qkv_proj":
      return ["q_proj", "k_proj", "v_proj"].map { root + $0 }
    case "embed_q", "unembed_out":
      return [root + "kv_b_proj"]
    default:
      let expertMarker = "switch_mlp."
      let aliases = ["gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"]
      if root.hasSuffix(expertMarker), let alias = aliases[leaf] {
        let mixture = root.dropLast(expertMarker.count)
        return (0..<experts).map { "\(mixture)experts.\($0).\(alias)" }
      }
      return [module]
    }
  }

  private static func validatePacked(
    _ weight: MLXArray,
    denseShape: [Int],
    weights: [String: MLXArray],
    module: String,
    config: Quantization
  ) throws {
    guard let width = denseShape.last, width.isMultiple(of: config.groupSize) else {
      throw invalid(module)
    }
    let (bits, overflow) = width.multipliedReportingOverflow(by: config.bits)
    guard !overflow, bits.isMultiple(of: UInt32.bitWidth),
      weight.shape == Array(denseShape.dropLast()) + [bits / UInt32.bitWidth],
      let scales = weights[module + ".scales"], let biases = weights[module + ".biases"],
      scales.shape == Array(denseShape.dropLast()) + [width / config.groupSize],
      scales.shape == biases.shape, scales.dtype.isFloatingPoint, biases.dtype == scales.dtype
    else { throw invalid(module) }
  }

  private static func invalid(_ name: String) -> ModelFactoryError {
    .invalidConfiguration(
      "Kimi K3 checkpoint is missing a compatible tensor or affine layout at \(name).")
  }
}
