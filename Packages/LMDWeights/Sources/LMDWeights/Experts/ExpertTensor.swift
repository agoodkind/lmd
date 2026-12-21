//
//  ExpertTensor.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import MLX

// One open file per shard. Validate the index and read expert bytes on the same descriptor.
public struct ExpertTensor {
  static let stackedRank = 3

  public struct Header: Decodable {
    private static let boundCount = 2
    public let shape: [Int]
    public let dtype: String
    public let dataOffsets: [Int64]

    enum CodingKeys: String, CodingKey {
      case dtype, shape
      case dataOffsets = "data_offsets"
    }

    public func storageType() throws -> DType {
      switch dtype {
      case "BF16": .bfloat16
      case "F16": .float16
      case "F32": .float32
      case "U32": .uint32
      case "U8": .uint8
      default: throw ExpertCheckpointError.invalid("Unsupported weight type \(dtype).")
      }
    }

    func span(name: String, capacity: Int64) throws -> Range<Int64> {
      guard dataOffsets.count == Self.boundCount, dataOffsets[0] >= 0,
        dataOffsets[0] <= dataOffsets[1], dataOffsets[1] <= capacity
      else { throw ExpertCheckpointError.invalid("Check the byte range of \(name).") }
      // MLX reads the complete header even when it skips the stacked expert arrays.
      var byteCount: Int
      switch dtype {
      case "BOOL", "U8", "I8", "F8_E4M3", "F8_E8M0": byteCount = 1
      case "U16", "I16", "BF16", "F16": byteCount = MemoryLayout<UInt16>.size
      case "U32", "I32", "F32": byteCount = MemoryLayout<UInt32>.size
      case "U64", "I64", "C64": byteCount = MemoryLayout<UInt64>.size
      default: throw ExpertCheckpointError.invalid("Unsupported type for \(name).")
      }
      for dimension in shape {
        let (size, overflow) = byteCount.multipliedReportingOverflow(by: dimension)
        guard !overflow, dimension >= 0, dimension <= Int32.max else {
          throw ExpertCheckpointError.invalid("Check the dimensions of \(name).")
        }
        byteCount = size
      }
      guard byteCount == dataOffsets[1] - dataOffsets[0] else {
        throw ExpertCheckpointError.invalid("The byte range does not match the shape of \(name).")
      }
      return dataOffsets[0]..<dataOffsets[1]
    }
  }

  let handle: FileHandle
  let name: String
  let shape: [Int]
  let dtype: DType
  let offset: Int64
  let bytes: Int

  init(_ record: Header, handle: FileHandle, name: String, offset: Int64, experts: Int) throws {
    guard record.shape.count == Self.stackedRank, record.shape.first == experts,
      record.shape.allSatisfy({ $0 > 0 && $0 <= Int32.max })
    else { throw ExpertCheckpointError.invalid("Check the stacked expert dimensions of \(name).") }
    let storage = try record.storageType()
    let elements = try ExpertAllocation.multiply(
      record.shape[1], record.shape[Self.stackedRank - 1])
    bytes = try ExpertAllocation.multiply(elements, storage.size)
    self.handle = handle
    self.name = name
    self.offset = offset
    self.shape = Array(record.shape.dropFirst())
    dtype = storage
  }

}

// MARK: - ExpertTensor

extension ExpertTensor {
  private struct Index: Decodable {
    let weightMap: [String: String]

    enum CodingKeys: String, CodingKey { case weightMap = "weight_map" }
  }

  private static func assignments(in directory: URL) throws -> [String: String]? {
    let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
    guard FileManager.default.fileExists(atPath: indexURL.path) else { return nil }
    let decoded = try JSONDecoder().decode(Index.self, from: Data(contentsOf: indexURL))
    guard !decoded.weightMap.isEmpty else {
      throw ExpertCheckpointError.invalid("The safetensors index is empty.")
    }
    for file in Set(decoded.weightMap.values) {
      guard !file.hasPrefix("/"), !file.split(separator: "/").contains(".."),
        file.hasSuffix(".safetensors"),
        FileManager.default.fileExists(atPath: directory.appendingPathComponent(file).path)
      else { throw ExpertCheckpointError.invalid("Check the indexed shard \(file).") }
    }
    return decoded.weightMap
  }

  private struct Records: Decodable {
    let tensors: [String: Header]

    init(from decoder: Decoder) throws {
      let entries = try decoder.singleValueContainer().decode([String: Field].self)
      tensors = entries.compactMapValues(\.tensor)
    }

    private struct Field: Decodable {
      let tensor: Header?

      init(from decoder: Decoder) throws {
        if decoder.codingPath.last?.stringValue == "__metadata__" {
          let metadata = try decoder.singleValueContainer()
          if !metadata.decodeNil() {
            _ = try metadata.decode([String: String].self)
          }
          tensor = nil
        } else {
          tensor = try Header(from: decoder)
        }
      }
    }
  }

  private struct Shard {
    let records: Records
    let start: Int64
    let capacity: Int64
  }

  private static func readShard(_ handle: FileHandle, name: String) throws -> Shard {
    let prefix = MemoryLayout<UInt64>.size
    let maximumHeader: UInt64 = 100_000_000
    let size = try handle.seekToEnd()
    try handle.seek(toOffset: 0)
    guard let data = try handle.read(upToCount: prefix), data.count == prefix else {
      throw ExpertCheckpointError.truncated(name)
    }
    let length = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian
    guard length > 0, length < maximumHeader, size <= Int64.max, size >= length + UInt64(prefix),
      let bytes = try handle.read(upToCount: Int(length)), bytes.count == length
    else { throw ExpertCheckpointError.invalid("Check the header of \(name).") }
    let records = try JSONDecoder().decode(Records.self, from: bytes)
    let start = Int64(length) + Int64(prefix)
    return Shard(records: records, start: start, capacity: Int64(size) - start)
  }

  public static func collect(
    directory: URL,
    files: [URL],
    experts: Int,
    strictIndex: Bool = true,
    namespace: String = ".mlp.switch_mlp.",
    observe: (String, Header) -> Void
  ) throws -> [String: ExpertTensor] {
    let index = try strictIndex ? assignments(in: directory) : nil
    var tensors = [String: ExpertTensor]()
    var names = Set<String>()
    for url in files {
      try Task.checkCancellation()
      let handle = try FileHandle(forReadingFrom: url)
      let shard = try readShard(handle, name: url.lastPathComponent)
      var ranges = [Range<Int64>]()
      for (name, record) in shard.records.tensors {
        guard names.insert(name).inserted else {
          throw ExpertCheckpointError.invalid("Duplicate tensor \(name).")
        }
        if let index {
          guard let file = index[name],
            directory.appendingPathComponent(file).standardizedFileURL
              == url.standardizedFileURL
          else {
            throw ExpertCheckpointError.invalid("Check the shard assignment for \(name).")
          }
        }
        let span = try record.span(name: name, capacity: shard.capacity)
        observe(name, record)
        if !span.isEmpty { ranges.append(span) }
        if name.contains(".mlp.experts."),
          name.hasPrefix("model.layers.") || name.hasPrefix("model.language_model.layers.")
            || name.hasPrefix("language_model.model.layers.")
        {
          throw ExpertCheckpointError.invalid("Use only stacked switch_mlp weights for \(name).")
        }
        if name.contains(namespace) {
          tensors[name] = try ExpertTensor(
            record,
            handle: handle,
            name: name,
            offset: shard.start + span.lowerBound,
            experts: experts)
        }
      }
      try check(ranges, capacity: shard.capacity, name: url.lastPathComponent)
    }
    if let index, names != Set(index.keys) {
      throw ExpertCheckpointError.invalid("The index references missing tensors.")
    }
    return tensors
  }

  private static func check(_ ranges: [Range<Int64>], capacity: Int64, name: String) throws {
    var position: Int64 = 0
    for range in ranges.sorted(by: { $0.lowerBound < $1.lowerBound }) {
      guard position == range.lowerBound else {
        throw ExpertCheckpointError.invalid("Overlapping or missing bytes in \(name).")
      }
      position = range.upperBound
    }
    guard position == capacity else {
      throw ExpertCheckpointError.invalid("Incorrect file size for \(name).")
    }
  }
}
