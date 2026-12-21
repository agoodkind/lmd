//
//  LlamaPartitionCache.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "LlamaPartitionCache")

public struct LlamaPartitionCache: Codable, Equatable, Sendable {
  public let checkpoint: Data
  public let offset: Int
  public let layerCount: Int
  public let shape: [Int]
  public let precision: Precision
  public let tensorBytes: Int
  private let recurrent: Recurrent?

  private struct Recurrent: Codable, Equatable, Sendable {
    let indices: Set<Int>
    let history: [Int]
    let state: [Int]
    let historyBytes: Int
    let stateBytes: Int

    init(_ text: Qwen35TextConfiguration, dtype: DType) throws {
      indices = Set(
        text.resolvedLayerTypes.indices.filter { index in
          text.resolvedLayerTypes[index] == "linear_attention"
        })
      let keys = text.linearNumKeyHeads * text.linearKeyHeadDim
      let values = text.linearNumValueHeads * text.linearValueHeadDim
      let channels = keys + keys + values
      history = [1, text.linearConvKernelDim - 1, channels]
      state = [1, text.linearNumValueHeads, text.linearValueHeadDim, text.linearKeyHeadDim]
      historyBytes = Int(try product(text.linearConvKernelDim - 1, channels, dtype.size))
      stateBytes = Int(try product(values, text.linearKeyHeadDim, DType.float32.size))
    }
  }

  public enum Precision: String, Codable, Sendable {
    case bfloat16
    case float16
    case float32

    init(_ dtype: DType) throws {
      switch dtype {
      case .float16: self = .float16
      case .float32: self = .float32
      case .bfloat16: self = .bfloat16
      default: throw LlamaPartition.InvalidInput("Unsupported partition activation precision.")
      }
    }

    var dtype: DType {
      switch self {
      case .float16: .float16
      case .float32: .float32
      case .bfloat16: .bfloat16
      }
    }
  }

  public struct Header: Codable, Sendable {
    public let layout: LlamaPartitionCache
    public let layer: Int

    public init(layout: LlamaPartitionCache, layer: Int) {
      self.layout = layout
      self.layer = layer
    }
  }

  init(
    checkpoint: Data,
    offset: Int,
    layers: Int,
    heads: Int,
    width: Int,
    dtype: DType,
    hybrid: Qwen35TextConfiguration? = nil
  ) throws {
    let sha256Length = 32
    guard checkpoint.count == sha256Length, offset > 0, layers > 0, heads > 0, width > 0 else {
      throw LlamaPartition.InvalidInput("Invalid checkpoint or cache dimensions.")
    }
    self.checkpoint = checkpoint
    self.offset = offset
    self.layerCount = layers
    shape = [1, heads, offset, width]
    precision = try Precision(dtype)
    let bytes = try Self.product(heads, offset, width, dtype.size)
    guard let count = Int(exactly: bytes) else {
      throw LlamaPartition.InvalidInput("The attention cache size exceeds the supported range.")
    }
    tensorBytes = count
    if let hybrid, hybrid.resolvedLayerTypes.contains("linear_attention") {
      recurrent = try Recurrent(hybrid, dtype: dtype)
    } else {
      recurrent = nil
    }
  }

  public func validate(_ header: Header, layer: Int) throws {
    guard header.layout == self, header.layer == layer, (0..<layerCount).contains(layer) else {
      throw LlamaPartition.InvalidInput(
        "Unexpected checkpoint, layer, offset or attention cache shape.")
    }
  }

  private static func product(_ factors: Int...) throws -> Int64 {
    try factors.reduce(Int64(1)) { partial, factor in
      let (result, overflow) = partial.multipliedReportingOverflow(by: Int64(factor))
      guard !overflow else { throw LlamaPartition.InvalidInput("Attention cache size overflow.") }
      return result
    }
  }

  public func byteCounts(layer: Int) throws -> (first: Int, second: Int) {
    guard (0..<layerCount).contains(layer) else {
      throw LlamaPartition.InvalidInput("Invalid layer for cache transfer.")
    }
    if let recurrent, recurrent.indices.contains(layer) {
      return (recurrent.historyBytes, recurrent.stateBytes)
    }
    return (tensorBytes, tensorBytes)
  }

  public var totalBytes: Int64 {
    get throws {
      let count = recurrent?.indices.count ?? 0
      let pair = 2
      let attention = try Self.product(layerCount - count, pair, tensorBytes)
      let linear = try Self.product(count, recurrent?.historyBytes ?? 0)
      let state = try Self.product(count, recurrent?.stateBytes ?? 0)
      guard let bytes = Int64(exactly: Int128(attention) + Int128(linear) + Int128(state)) else {
        throw LlamaPartition.InvalidInput("Cache transfer size overflow.")
      }
      return bytes
    }
  }

  func export(layer: Int, cache: KVCache) throws -> (Data, Data) {
    let sizes = try byteCounts(layer: layer)
    let tensors = cache.state
    let pair = 2
    guard tensors.count == pair, tensors[0].nbytes == sizes.first,
      tensors[1].nbytes == sizes.second, tensors[0].dtype == precision.dtype
    else { throw LlamaPartition.InvalidInput("Invalid partition cache size or precision.") }
    if let recurrent, recurrent.indices.contains(layer) {
      guard cache is MambaCache, tensors[0].shape == recurrent.history,
        tensors[1].shape == recurrent.state, tensors[1].dtype == .float32
      else { throw LlamaPartition.InvalidInput("Invalid recurrent cache layout.") }
    } else {
      guard cache is KVCacheSimple, cache.offset == offset, tensors[0].shape == shape,
        tensors[1].shape == shape, tensors[1].dtype == precision.dtype
      else { throw LlamaPartition.InvalidInput("Invalid attention cache layout.") }
    }
    return (tensors[0].asData().data, tensors[1].asData().data)
  }

  func restore(layer: Int, first: Data, second: Data) throws -> KVCache {
    let sizes = try byteCounts(layer: layer)
    guard first.count == sizes.first, second.count == sizes.second else {
      throw LlamaPartition.InvalidInput("The cache payload does not match the layer dimensions.")
    }
    if let recurrent, recurrent.indices.contains(layer) {
      let cache = MambaCache()
      cache.state = [
        MLXArray(first, recurrent.history, dtype: precision.dtype),
        MLXArray(second, recurrent.state, dtype: .float32),
      ]
      try checkedEval(cache.state)
      return cache
    }
    let cache = KVCacheSimple()
    let history = cache.update(
      keys: MLXArray(first, shape, dtype: precision.dtype),
      values: MLXArray(second, shape, dtype: precision.dtype))
    try checkedEval(history.0, history.1)
    guard cache.offset == offset else {
      throw LlamaPartition.InvalidInput("The restored cache offset does not match the prompt.")
    }
    return cache
  }

  public var hasRecurrentLayers: Bool { recurrent != nil }

  /// Restore one layer at a time. Keep space for incoming data and the MLX copies.
  public func restoreBytes(positions: Int, allocation: (Int64) throws -> Int64) throws -> Int64 {
    let step = KVCacheSimple().step
    let count = recurrent?.indices.count ?? 0
    guard offset > 0, positions >= offset, positions <= Int32.max, count <= layerCount else {
      throw LlamaPartition.InvalidInput("Check the prompt and local decode lengths.")
    }
    let rows = ((positions + step - 1) / step) * step
    let pair: Int128 = 2
    let copies: Int128 = 2
    let history = try allocation(Int64(recurrent?.historyBytes ?? 0))
    let state = try allocation(Int64(recurrent?.stateBytes ?? 0))
    let linear = Int128(history) + Int128(state)
    let attention = try allocation(Self.product(rows, tensorBytes / offset))
    let cache = Int128(layerCount - count) * pair * Int128(attention) + Int128(count) * linear
    let input = try layerCount > count ? Int128(allocation(Int64(tensorBytes))) * pair : 0
    guard let bytes = Int64(exactly: cache + copies * max(linear, input)), bytes >= 0 else {
      throw LlamaPartition.InvalidInput("Local cache size overflow.")
    }
    return bytes
  }

  func validateBudget(available: Int64, weightBytes: Int64, positions: Int) throws {
    let cache = try restoreBytes(positions: positions) { $0 }
    let required = Int128(weightBytes) + Int128(cache)
    guard required <= available else {
      throw LlamaPartition.InvalidInput(
        "Local decode needs \(required) bytes for weights, cache and transfer. The budget is \(available)."
      )
    }
    log.info("cluster.local_budget_checked bytes=\(available, privacy: .public)")
  }
}
