//
//  MiMoRotaryParameters.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX

public struct MiMoRotaryParameters: Codable, Sendable {
  var type: String?
  var ropeType: String?
  var ropeTheta: Float?
  var partialRotaryFactor: Float?
  var factor: Float?

  enum CodingKeys: String, CodingKey {
    case type, factor
    case ropeType = "rope_type"
    case ropeTheta = "rope_theta"
    case partialRotaryFactor = "partial_rotary_factor"
  }
}

// MARK: - MiMoTensor

extension MiMoTensor {
  public static func validateAttention(
    attentionValueScale: Float?,
    partialRotaryFactor: Float,
    theta: (full: Float, local: Float),
    parameters: [MiMoRotaryParameters?],
    heads: [Attention]
  ) throws {
    guard let attentionValueScale, attentionValueScale.isFinite, attentionValueScale > 0,
      partialRotaryFactor > 0, partialRotaryFactor <= 1,
      theta.full > 0, theta.local > 0
    else {
      throw Invalid(reason: "Check the MiMo V2 attention and rotary scales.")
    }
    for case let rope? in parameters {
      guard rope.type ?? "default" == "default", rope.ropeType ?? "default" == "default",
        rope.factor ?? 1 == 1, rope.ropeTheta ?? theta.full == theta.full,
        rope.partialRotaryFactor ?? partialRotaryFactor == partialRotaryFactor
      else {
        throw Invalid(reason: "Use matching default rotary parameters for MiMo V2.")
      }
    }
    let rotaryPairWidth = 2
    for head in heads {
      guard head.queries > 0, head.keys > 0, head.queries.isMultiple(of: head.keys),
        head.values > 0,
        let rotary = Int(exactly: (Float(head.width) * partialRotaryFactor).rounded(.down)),
        rotary > 0, rotary.isMultiple(of: rotaryPairWidth)
      else {
        throw Invalid(reason: "Check the MiMo V2 head dimensions.")
      }
    }
  }

  public static func mergeSplitExperts(
    _ weights: inout [String: MLXArray], layers: Int, experts: Int?
  ) throws {
    for index in 0..<layers {
      let prefix = "model.layers.\(index).mlp."
      let source = prefix + "experts."
      let keys = weights.keys.filter { $0.hasPrefix(source) }
      guard !keys.isEmpty else { continue }
      guard let expertCount = experts, expertCount > 0 else {
        throw Invalid(reason: "Missing MiMo V2 Flash expert count for layer \(index).")
      }

      try merge(&weights, prefix: prefix, source: source, keys: keys, expertCount: expertCount)
    }
  }

  private static func merge(
    _ weights: inout [String: MLXArray],
    prefix: String,
    source: String,
    keys: [String],
    expertCount: Int
  ) throws {
    let matrixRank = 2
    for projection in ["gate_proj", "down_proj", "up_proj"] {
      for field in ["weight", "scales", "biases"] {
        let suffix = ".\(projection).\(field)"
        let split = keys.filter { $0.hasSuffix(suffix) }
        guard !split.isEmpty else { continue }
        let destination = prefix + "switch_mlp" + suffix
        guard weights[destination] == nil, split.count <= expertCount else {
          throw Invalid(
            reason: "Conflicting MiMo V2 Flash expert tensors for \(destination).")
        }
        let names = (0..<expertCount).map { "\(source)\($0)\(suffix)" }
        let tensors = try names.map { name in
          guard let tensor = weights[name] else {
            throw Invalid(reason: "Missing MiMo V2 Flash expert tensor \(name).")
          }
          return tensor
        }
        guard let first = tensors.first, first.ndim == matrixRank,
          tensors.allSatisfy({ $0.shape == first.shape && $0.dtype == first.dtype })
        else {
          throw Invalid(
            reason: "Incompatible MiMo V2 Flash expert shapes or types for \(destination).")
        }
        for name in names { weights.removeValue(forKey: name) }
        weights[destination] = MLX.stacked(tensors)
      }
    }
  }
}
