//
//  LocalLoRAAdapter.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// A local adapter revision. Inspection validates the layout without creating MLX tensors.
public struct LocalLoRAAdapter: Sendable {
  public let directory: URL
  public let sourceURL: URL
  public let digest: String
  public let weightBytes: Int64
  public let bufferSizes: [Int64]
  public let largestShardBytes: Int64

  /// Reserve the rank activation and output delta for every targeted projection.
  /// Mixed activation and adapter precisions can promote both products to Float32.
  public func workspaceBytes(tokens: Int64) throws -> Int64 {
    guard tokens >= 0 else { throw Failure("Use a nonnegative LoRA token count.") }
    var elements: Int64 = 0
    for pair in pairs {
      let added = Int64(pair.rank) + Int64(pair.output)
      guard added <= Int64.max - elements else { throw Failure("LoRA workspace size overflow.") }
      elements += added
    }
    let width = Int64(MemoryLayout<Float>.size)
    guard tokens == 0 || elements <= Int64.max / width / tokens else {
      throw Failure("LoRA workspace size overflow.")
    }
    return tokens * elements * width
  }

  struct Failure: LocalizedError, CustomStringConvertible {
    let description: String
    var errorDescription: String? { description }

    init(_ message: String) { description = message }
  }

  struct Shard: Sendable {
    let url: URL
    let hash: SHA256.Digest
  }

  typealias Pair = LoRAProjection

  let shards: [Shard]
  let pairs: [Pair]
  let numLayers: Int?
  let transposeWeights: Bool
  let decodeWeights: @Sendable (Data) throws -> [String: MLXArray]

  public func validateGGUF(at url: URL) throws {
    try GGUFModelInfo.withAdapterShapes(
      at: url, requiresQwen2: sourceURL != directory, validate: validateProjections)
  }

  /// Apply only complete targets. The caller must finish loading before serving requests.
  public func load(into model: any LanguageModel) throws {
    guard let lora = model as? any LoRAModel else { throw ModelAdapterError.incompatibleModelType }
    let layers = lora.loraLayers
    if let count = numLayers, count > 0,
      count > layers.count || pairs.contains(where: { $0.layer < layers.count - count })
    {
      throw Failure("Check the LoRA decoder layer count and target indices.")
    }
    var weights = [String: MLXArray]()
    for shard in shards {
      try Task.checkCancellation()
      // Decode the same bytes that passed the revision check.
      let data = try Data(contentsOf: shard.url)
      guard SHA256.hash(data: data) == shard.hash else {
        throw Failure("The LoRA weights changed after inspection. Reload the adapter.")
      }
      let arrays = try decodeWeights(data)
      try checkedEval(Array(arrays.values))
      for (key, value) in arrays {
        guard weights.updateValue(value, forKey: key) == nil,
          isFinite(value, stream: .cpu).all(stream: .cpu).item(Bool.self)
        else { throw Failure("Duplicate or nonfinite LoRA tensor \(key).") }
      }
    }
    var updates = [(String, Module)]()
    let paths = Dictionary(
      model.namedModules().map { (ObjectIdentifier($0.1), $0.0) }
    ) { first, _ in first }
    for pair in pairs {
      try Task.checkCancellation()
      guard layers.indices.contains(pair.layer),
        let root = paths[ObjectIdentifier(layers[pair.layer])],
        let linear = layers[pair.layer].namedModules().first(where: { $0.0 == pair.name })?.1
          as? Linear,
        type(of: linear) == Linear.self || type(of: linear) == QuantizedLinear.self,
        linear.shape == (pair.output, pair.input),
        let left = weights[pair.leftKey], let right = weights[pair.rightKey]
      else { throw Failure("Incompatible LoRA projection at layer \(pair.layer) \(pair.name).") }
      let adapter = LoRALinear.from(linear: linear, rank: pair.rank, scale: pair.scale)
      adapter.train(false)
      let parameters: [String: MLXArray] = [
        "lora_a": transposeWeights ? left.transposed() : left,
        "lora_b": transposeWeights ? right.transposed() : right,
      ]
      try adapter.update(
        parameters: .unflattened(parameters), verify: [.shapeMismatch, .noUnusedKeys])
      updates.append((root + "." + pair.name, adapter))
    }
    try replaceModules(updates, in: model)
    model.invalidateCompiledTraces()
    try model.prepare()
    eval(model)
  }
}
