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

private let log = AppLogger.logger(category: "LlamaPartitionCache")

public struct LlamaPartitionCache: Codable, Equatable, Sendable {
  public let checkpoint: Data
  public let offset: Int
  public let layerCount: Int
  public let shape: [Int]
  public let precision: Precision
  public let tensorBytes: Int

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
    dtype: DType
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

  func validateBudget(
    available: Int64, weights: [String: MLXArray], positions: Int, step: Int
  ) throws {
    // KVCacheSimple grows by whole blocks. During restore one layer also needs
    // its two incoming buffers and the MLX copies used to initialize the cache.
    let pair = 2
    let copies = 2
    let rows = ((positions + step - 1) / step) * step
    let cache = try Self.product(layerCount, pair, rows, tensorBytes / offset)
    let scratch = try Self.product(pair, copies, tensorBytes)
    let weightBytes = weights.values.reduce(Int128(0)) { $0 + Int128($1.nbytes) }
    let required = weightBytes + Int128(cache) + Int128(scratch)
    guard required <= available else {
      throw LlamaPartition.InvalidInput(
        "Local decode needs \(required) bytes for weights, cache and transfer. The budget is \(available)."
      )
    }
    log.info("cluster.local_budget_checked bytes=\(available, privacy: .public)")
  }
}
