//
//  LlamaWeightInventory.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "LlamaWeightInventory")

public struct LlamaWeightInventory: Sendable {
  public static let prefixSize = MemoryLayout<UInt64>.size
  private static let maximumHeaderBytes = 100_000_000
  private let model: Configuration
  private let quantization: LlamaQuantization
  private let hybrid: Qwen35PartitionConfiguration?
  private var weights: [String: Tensor] = [:]

  private struct Configuration: Decodable, Sendable {
    let modelType: PartitionArchitecture
    let numHiddenLayers: Int
    let tieWordEmbeddings: Bool
    let hiddenSize: Int64?
    let intermediateSize: Int64?
    let numAttentionHeads: Int64?
    let numKeyValueHeads: Int64?
    let headDim: Int64?
    let vocabSize: Int64?

    func dimensions(_ path: String) throws -> [Int64]? {
      guard let hiddenSize else { return nil }
      if path == "model.embed_tokens" || path == "lm_head" {
        return vocabSize.map { [$0, hiddenSize] }
      }
      if modelType == .qwen3, path.hasSuffix(".q_norm") || path.hasSuffix(".k_norm") {
        guard let headDim else { throw Invalid("Supply head_dim for Qwen3.") }
        return [headDim]
      }
      if path.hasSuffix("norm") { return [hiddenSize] }
      if path.contains(".mlp.") {
        return intermediateSize.map { inner in
          path.hasSuffix(".down_proj") ? [hiddenSize, inner] : [inner, hiddenSize]
        }
      }
      guard let heads = numAttentionHeads, let kv = numKeyValueHeads else { return nil }
      if modelType == .qwen3, let headDim {
        // The shared configuration check bounds both products to Int32 dimensions.
        if path.hasSuffix(".o_proj") { return [hiddenSize, heads * headDim] }
        let projectionHeads = path.hasSuffix(".q_proj") ? heads : kv
        return [projectionHeads * headDim, hiddenSize]
      }
      guard heads > 0, kv > 0, hiddenSize > 0, hiddenSize.isMultiple(of: heads),
        heads.isMultiple(of: kv), headDim == nil || headDim == hiddenSize / heads
      else { throw Invalid("Check the attention head dimensions.") }
      let grouped = path.hasSuffix(".k_proj") || path.hasSuffix(".v_proj")
      return [grouped ? hiddenSize / heads * kv : hiddenSize, hiddenSize]
    }
  }

  private struct HeaderValue: Decodable {
    let tensor: Tensor?

    init(from decoder: Decoder) throws {
      // MLX can write null or a string dictionary with keys that overlap tensor fields.
      if decoder.codingPath.last?.stringValue == "__metadata__" {
        tensor = nil
      } else {
        tensor = try Tensor(from: decoder)
      }
    }
  }

  private struct Tensor: Decodable, Sendable {
    let dtype: String?
    let dataOffsets: [Int64]?
    let shape: [Int64]?

    enum CodingKeys: String, CodingKey {
      case dataOffsets = "data_offsets"
      case dtype
      case shape
    }

    func range() throws -> Range<Int64> {
      let endpoints = 2
      guard let offsets = dataOffsets, offsets.count == endpoints,
        offsets[0] >= 0, offsets[1] > offsets[0], let shape, let dtype
      else { throw Invalid("Invalid safetensors shape or offsets.") }
      let half = Int64(MemoryLayout<UInt16>.size)
      let single = Int64(MemoryLayout<Float>.size)
      let widths = ["BF16": half, "F16": half, "F32": single, "U32": single]
      guard var bytes = widths[dtype] else {
        throw Invalid("Use FP16, BF16, FP32 or packed affine U32 weights.")
      }
      for dimension in shape {
        let (size, overflow) = bytes.multipliedReportingOverflow(by: dimension)
        guard dimension > 0, !overflow else { throw Invalid("Invalid weight dimensions.") }
        bytes = size
      }
      guard bytes == offsets[1] - offsets[0] else {
        throw Invalid("The tensor shape does not match its stored size.")
      }
      return offsets[0]..<offsets[1]
    }

    func byteCount() throws -> Int64 {
      let span = try range()
      return span.upperBound - span.lowerBound
    }
  }

  struct Invalid: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
      errorDescription = message
    }
  }

  public init(configuration: Data) throws {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let metadata = try PartitionArchitecture.validatedConfiguration(
      configuration, preserving: JSONValue.self)
    model = try decoder.decode(Configuration.self, from: metadata)
    quantization = try LlamaQuantization(configuration: metadata)
    if model.modelType == .qwen35 {
      hybrid = try Qwen35PartitionConfiguration(configuration: metadata)
    } else {
      hybrid = nil
    }
    guard model.numHiddenLayers > 0 else {
      throw Invalid("Provide a checkpoint with at least one decoder layer.")
    }
  }

  public static func headerLength(_ prefix: Data) throws -> Int {
    guard prefix.count == prefixSize else { throw Invalid("Missing safetensors length prefix.") }
    let raw = prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    let length = UInt64(littleEndian: raw)
    guard length > 0, length <= maximumHeaderBytes else {
      throw Invalid("Invalid safetensors header length.")
    }
    return Int(length)
  }

  public mutating func add(header: Data, payloadBytes: UInt64) throws {
    let fields = try JSONDecoder().decode([String: HeaderValue].self, from: header)
    var tensors = [String: Tensor]()
    var entries: [(String, Range<Int64>)] = []
    for (path, tensor) in fields.compactMapValues(\.tensor) {
      let name = hybrid == nil ? path : Qwen35PartitionConfiguration.textPath(path)
      guard weights[name] == nil, tensors.updateValue(tensor, forKey: name) == nil else {
        throw Invalid("Duplicate weight \(name).")
      }
      entries.append((name, try tensor.range()))
    }
    var offset: Int64 = 0
    for (name, range) in entries.sorted(by: { $0.1.lowerBound < $1.1.lowerBound }) {
      guard range.lowerBound == offset else { throw Invalid("Invalid layout at \(name).") }
      offset = range.upperBound
    }
    guard offset == payloadBytes else {
      throw Invalid("The safetensors payload size does not match its header.")
    }
    weights.merge(tensors) { existing, _ in existing }
    log.debug("cluster.shard_counted tensors=\(entries.count, privacy: .public)")
  }

  public func request(peers: [LayerPartitionRequest.Peer]) throws -> LayerPartitionRequest {
    let embedding = try bytes(for: "model.embed_tokens")
    var final = ["model.norm"]
    if !model.tieWordEmbeddings {
      final.append("lm_head")
    } else if peers.count > 1 {
      // Separate workers each read the shared embedding matrix.
      final.append("model.embed_tokens")
    }
    var suffixes = [
      "input_layernorm", "post_attention_layernorm",
      "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
      "mlp.up_proj", "mlp.down_proj", "mlp.gate_proj",
    ]
    if model.modelType == .qwen3 { suffixes += ["self_attn.q_norm", "self_attn.k_norm"] }
    var layers: [Int64] = []
    for index in 0..<model.numHiddenLayers {
      if let hybrid {
        layers.append(try hybridLayerBytes(index, shapes: hybrid.layerShapes(index)))
      } else {
        let names = suffixes.map { "model.layers.\(index).\($0)" }
        layers.append(try sum(names))
      }
    }
    return LayerPartitionRequest(
      peers: peers,
      layerBytes: layers,
      firstOverheadBytes: embedding,
      lastOverheadBytes: try sum(final)
    )
  }

  // A projection and its two affine parameters can occupy different shards.
  private func bytes(for path: String, shape: [Int64]? = nil) throws -> Int64 {
    guard let weight = weights[path + ".weight"] else {
      throw Invalid("Missing tensor \(path).weight.")
    }
    let expected = try shape ?? model.dimensions(path)
    let matrix = try matrixBytes(for: path, weight: weight, expected: expected)
    let bias = weights[path + ".bias"]
    guard model.modelType.requiresBias(for: path) else {
      guard bias == nil else { throw Invalid("Unexpected bias for \(path).") }
      return matrix
    }
    guard let bias, bias.dtype != "U32", let rows = weight.shape?.first, bias.shape == [rows] else {
      throw Invalid("Provide a floating-point \(path).bias vector with one value per output.")
    }
    return try total([matrix, bias.byteCount()])
  }

  private func matrixBytes(for path: String, weight: Tensor, expected: [Int64]?) throws -> Int64 {
    guard weights[path + ".global_scale"] == nil else {
      throw Invalid("Remove the unsupported global scale for \(path).")
    }
    let scales = weights[path + ".scales"]
    let biases = weights[path + ".biases"]
    if weight.dtype != "U32" {
      guard scales == nil, biases == nil, expected == nil || expected == weight.shape else {
        throw Invalid(
          "Check the floating-point weight shape and remove affine tensors for \(path).")
      }
      return try weight.byteCount()
    }
    let matrixRank = 2
    guard !path.hasSuffix("norm"), let affine = quantization.settings(for: path),
      let scales, let biases, scales.dtype != "U32", scales.dtype == biases.dtype,
      let groups = scales.shape, groups == biases.shape, groups.count == matrixRank
    else { throw Invalid("Provide matching affine settings, scales and biases for \(path).") }
    let width = Int128(groups[1]) * Int128(affine.groupSize)
    let wordBits = Int128(UInt32.bitWidth)
    guard width <= Int32.max,
      weight.shape == [groups[0], Int64(width * Int128(affine.bits) / wordBits)],
      expected == nil || expected == [groups[0], Int64(width)]
    else { throw Invalid("The packed dimensions do not match the affine groups for \(path).") }
    return try total([weight.byteCount(), scales.byteCount(), biases.byteCount()])
  }

  private func sum(_ names: [String]) throws -> Int64 {
    try total(names.map { try bytes(for: $0) })
  }

  private func total(_ sizes: [Int64]) throws -> Int64 {
    var total: Int64 = 0
    for size in sizes {
      let (next, overflow) = total.addingReportingOverflow(size)
      guard !overflow else { throw Invalid("The weights exceed the supported byte count.") }
      total = next
    }
    return total
  }
}

// MARK: - LlamaWeightInventory

extension LlamaWeightInventory {
  func qwenTensorSizes() throws -> [String: Int64] {
    let text = weights.filter { name, _ in
      name.hasPrefix("model.layers.") || name.hasPrefix("model.embed_tokens.")
        || name == "model.norm.weight" || (!model.tieWordEmbeddings && name.hasPrefix("lm_head."))
    }
    return try text.mapValues { try $0.byteCount() }
  }

  private func hybridLayerBytes(_ index: Int, shapes: [String: [Int]]) throws -> Int64 {
    let sizes = try shapes.map { suffix, dimensions in
      let key = "model.layers.\(index).\(suffix)"
      let expected = dimensions.map(Int64.init)
      guard let tensor = weights[key] else { throw Invalid("Missing tensor \(key).") }
      if suffix.hasSuffix(".weight") {
        let path = String(key.dropLast(".weight".count))
        // MLX transposes the last two axes of raw PyTorch convolutions.
        if suffix == "linear_attn.conv1d.weight", tensor.shape != expected {
          var raw = expected
          raw.swapAt(1, expected.index(before: expected.endIndex))
          return try bytes(for: path, shape: raw)
        }
        return try bytes(for: path, shape: expected)
      }
      guard tensor.dtype != "U32", tensor.shape == expected else {
        throw Invalid("Provide a floating-point \(key) with shape \(expected).")
      }
      return try tensor.byteCount()
    }
    return try total(sizes)
  }
}
