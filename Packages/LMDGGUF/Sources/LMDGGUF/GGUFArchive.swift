//
//  GGUFArchive.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Foundation

public struct GGUFArchive: Sendable {
  public typealias Value = GGUFHeader.Value

  public struct Tensor: Sendable {
    public let shape: [Int]
    public let storage: GGUFStorage
    public let data: Data
    public private(set) var rowCapacity: Int
    public let ngramHead: Bool
    public let expertSpan: GGUFExpertSpan?

    public init(
      shape: [Int],
      storage: GGUFStorage,
      data: Data,
      rowCapacity: Int = 0,
      ngramHead: Bool = false,
      expertSpan: GGUFExpertSpan? = nil
    ) {
      self.shape = shape
      self.storage = storage
      self.data = data
      self.rowCapacity = rowCapacity
      self.ngramHead = ngramHead
      self.expertSpan = expertSpan
    }

    public var rowBytes: Int {
      shape[1] * rowPrecision.byteWidth
    }

    public var rowPrecision: RowPrecision {
      switch storage {
      case .bf16: .bfloat16
      case .f32, .i8, .i16, .i32, .i64, .f64, .q8K, .mxfp4: .float32
      default: .float16
      }
    }

    public enum RowPrecision {
      case bfloat16, float16, float32

      var byteWidth: Int {
        self == .float32 ? MemoryLayout<Float>.size : MemoryLayout<Float16>.size
      }
    }

    public func inputRows(budget: Int) throws -> Self {
      let rank = 2
      let minimumRatio: Int64 = 4
      let maximumRows = 4_096
      guard budget > 0, shape.count == rank, try storage.byteCount(shape) == data.count
      else { throw GGUFError("Check the embedding dimensions, data length and cache budget.") }
      let full = try storage.weightBytes(elements: Int64(shape[0]) * Int64(shape[1]))
      guard full / minimumRatio >= budget else { return self }
      guard rowBytes <= budget else {
        throw GGUFError("One embedding row exceeds the cache budget.")
      }
      var result = self
      result.rowCapacity = min(maximumRows, budget / rowBytes)
      return result
    }
  }

  public private(set) var metadata: [String: Value] = [:]
  public private(set) var tensors: [String: Tensor] = [:]
  public private(set) var shardURLs: [URL] = []

  public let streamExperts: Bool

  public init(url: URL, streamExperts: Bool = false) throws {
    self.streamExperts = streamExperts
    try append(url: url, index: 0)
    let parts = try GGUFHeader.remainingShards(first: url, metadata: metadata)
    for (offset, part) in parts.enumerated() {
      try append(url: part, index: offset + 1)
    }
    if let expected = integer("split.tensors.count"), tensors.count != expected {
      throw GGUFError(
        "Expected \(expected) tensors across all shards, found \(tensors.count).")
    }
    if metadata.keys.contains(where: { $0.contains("hadamard") })
      || tensors.values.contains(where: { $0.storage == .pq2Zero })
    {
      guard case .text("qwen35") = metadata["general.architecture"] else {
        throw GGUFError("Prism rotation requires dense Qwen3.5 weights.")
      }
    }
  }

  public func integer(_ key: String) -> Int? {
    GGUFHeader.integer(key, in: metadata)
  }

  public init(singleFile data: Data, source: URL) throws {
    streamExperts = false
    try parse(data, url: source, index: 0, shard: nil)
    guard metadata["split.count"] == nil else {
      throw GGUFError("Use a single GGUF LoRA file.")
    }
  }

  private mutating func append(url: URL, index: Int) throws {
    try Task.checkCancellation()
    let shard: GGUFExpertShard?
    let data: Data
    if streamExperts {
      // Parse the shard and read its experts through the same open file.
      let file = try GGUFExpertShard(url: url)
      let size = file.size
      guard let address = mmap(nil, size, PROT_READ, MAP_PRIVATE, file.handle.fileDescriptor, 0),
        address != MAP_FAILED
      else { throw GGUFError("Cannot map GGUF shard \(url.lastPathComponent).") }
      shard = file
      data = Data(bytesNoCopy: address, count: size, deallocator: .unmap)
    } else {
      shard = nil
      data = try Data(contentsOf: url, options: .alwaysMapped)
    }
    try parse(data, url: url, index: index, shard: shard)
    try shard?.validate()
    shardURLs.append(url)
  }

  private mutating func parse(_ data: Data, url: URL, index: Int, shard: GGUFExpertShard?) throws {
    let header = try GGUFHeader(data: data, source: url, index: index, first: metadata)
    if index == 0 { metadata = header.metadata }
    for entry in header.tensors {
      let name = entry.name
      guard tensors[name] == nil else { throw GGUFError("Invalid or duplicate tensor \(name).") }
      if let shard, name.hasSuffix("_exps.weight") {
        let span = GGUFExpertSpan(
          shard: shard, name: name, start: entry.range.lowerBound, count: entry.range.count)
        tensors[name] = Tensor(
          shape: entry.shape, storage: entry.storage, data: Data(), expertSpan: span)
      } else {
        tensors[name] = Tensor(shape: entry.shape, storage: entry.storage, data: data[entry.range])
      }
    }
  }
}
