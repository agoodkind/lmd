//
//  GGUFModelWeights.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import LMDGGUF
import MLX
import MLXNN

public struct GGUFModelWeights {
  public typealias EmbeddingFactory = (GGUFArchive.Tensor, MLXArray?) -> Embedding

  public private(set) var weights: [String: MLXArray] = [:]
  public private(set) var bits: [String: Int] = [:]
  public private(set) var replacements: [(String, Module)] = []
  public let vectors: [Int: MLXArray]

  public init(
    tensors: [String: GGUFArchive.Tensor],
    embedding: EmbeddingFactory
  ) throws {
    vectors = [:]
    for (path, tensor) in tensors {
      if tensor.rowCapacity > 0 {
        add(tensor, path: path, embedding: embedding)
      } else {
        bits[path] = try tensor.materialize(path: path, into: &weights)
      }
    }
  }

  public init(
    layout: GGUFHybridLayout,
    valueHeads: Int,
    removingPrefix prefix: String,
    prediction: Bool,
    embedding: EmbeddingFactory
  ) throws {
    vectors = layout.rotation?.signs.mapValues { MLXArray($0) } ?? [:]
    for binding in layout.bindings where binding.destination.hasPrefix("mtp.") == prediction {
      guard binding.destination.hasPrefix(prefix) else {
        throw GGUFError("Invalid language weight prefix for \(binding.destination).")
      }
      let path = String(binding.destination.dropFirst(prefix.count))
      if let tensor = binding.sources.first, tensor.rowCapacity > 0 {
        add(tensor, path: path, embedding: embedding)
      } else {
        try load(binding, path: path, layout: layout, valueHeads: valueHeads)
      }
    }
  }

  private mutating func add(
    _ tensor: GGUFArchive.Tensor,
    path: String,
    embedding: EmbeddingFactory
  ) {
    let signs = vectors[tensor.shape[1]]
    let table = embedding(tensor, signs)
    weights["\(path).weight"] = table.weight
    if let signs { weights["\(path).signs"] = signs }
    replacements.append((path, table))
  }

  private mutating func load(
    _ binding: GGUFHybridLayout.Binding,
    path: String,
    layout: GGUFHybridLayout,
    valueHeads: Int
  ) throws {
    let partPrefix = "part."
    var parts: [String: [MLXArray]] = [:]
    var width: Int?
    for tensor in binding.sources {
      var arrays: [String: MLXArray] = [:]
      width = try tensor.materialize(path: "part", into: &arrays)
      for (key, array) in arrays {
        parts[String(key.dropFirst(partPrefix.count)), default: []].append(array)
      }
    }
    if case .splitExperts = binding.operation {
      for (key, arrays) in parts {
        let pair = arrays[0].split(axis: 1)
        weights["\(path).gate_proj.\(key)"] = pair.0
        weights["\(path).up_proj.\(key)"] = pair.1
      }
      bits["\(path).gate_proj"] = width
      bits["\(path).up_proj"] = width
      return
    }
    bits[path] = width
    for (suffix, arrays) in parts {
      var array = arrays.count == 1 ? arrays[0] : concatenated(arrays, axis: 0)
      if width == nil { array = array.reshaped(binding.shape) }
      var key = "\(path).\(suffix)"
      switch binding.operation {
      case .direct, .splitExperts: break
      case let .valueRows(prefix, dim):
        array = try grouped(array, layout: layout, axis: 0, prefix: prefix, dim: dim)
      case .valueColumns:
        array = try grouped(
          array,
          layout: layout,
          axis: 1,
          prefix: 0,
          dim: array.dim(1) / valueHeads)
        // Metal uses different FP32 precision for column-major projection weights.
        array = MLX.contiguous(array)
      case .deltaTime, .decay:
        key = path
        array = try grouped(array, layout: layout, axis: 0, prefix: 0, dim: 1)
        if case .decay = binding.operation {
          guard array.asArray(Float.self).allSatisfy({ $0.isFinite && $0 < 0 }) else {
            throw GGUFError("Expected negative Qwen state-space decay values.")
          }
          array = MLX.log(-array)
        }
      }
      eval(array)
      weights[key] = array
    }
  }

  private func grouped(
    _ array: MLXArray,
    layout: GGUFHybridLayout,
    axis: Int,
    prefix: Int,
    dim: Int
  ) throws -> MLXArray {
    guard let order = try layout.order(count: array.dim(axis), prefix: prefix, dim: dim) else {
      return array
    }
    return take(array, MLXArray(order), axis: axis)
  }
}
