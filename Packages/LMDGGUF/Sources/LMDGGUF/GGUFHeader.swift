//
//  GGUFHeader.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

/// Byte ranges refer to the start of this shard. The header never retains the mapped weights.
public struct GGUFHeader: Sendable {
  public enum Value: Sendable {
    case integer(Int)
    case float(Float)
    case floats([Float])
    case text(String)
    case strings([String])
    case integers([Int])
    case unused
  }

  public struct Tensor: Sendable {
    public let name: String
    public let shape: [Int]
    public let storage: GGUFStorage
    public let range: Range<Int>
  }

  public let metadata: [String: Value]
  public let tensors: [Tensor]

  private static let magic: UInt32 = 0x4655_4747
  private static let version: UInt32 = 3
  private static let defaultAlignment = 32
  private static let maximumParts = 99_999

  public init(
    data: Data,
    source: URL,
    index: Int,
    first: [String: Value]
  ) throws {
    self = try data.withUnsafeBytes { bytes in
      var reader = GGUFReader(bytes: bytes)
      return try Self(reader: &reader, source: source, index: index, first: first)
    }
  }

  private init(
    reader: inout GGUFReader,
    source: URL,
    index: Int,
    first: [String: Value]
  ) throws {
    guard try reader.read(UInt32.self) == Self.magic,
      try reader.read(UInt32.self) == Self.version
    else { throw GGUFError("Expected a little-endian GGUF v3 file at \(source.path).") }
    let tensorCount = try reader.size()
    let metadataCount = try reader.size()
    var values = [String: Value]()
    for _ in 0..<metadataCount {
      let key = try reader.string()
      guard values[key] == nil else { throw GGUFError("Duplicate metadata \(key).") }
      values[key] = try reader.value(for: key)
    }
    metadata = index == 0 ? values : first
    if index > 0 || (Self.integer("split.count", in: metadata) ?? 1) > 1 {
      guard case .integer(let part) = values["split.no"], part == index,
        case .integer(let total) = values["split.count"],
        total == Self.integer("split.count", in: metadata)
      else { throw GGUFError("Inconsistent shard metadata in \(source.lastPathComponent).") }
    }
    let alignment = Self.integer("general.alignment", in: values) ?? Self.defaultAlignment
    guard alignment > 0, alignment.nonzeroBitCount == 1 else {
      throw GGUFError("Invalid tensor alignment.")
    }
    var entries = [Entry]()
    for _ in 0..<tensorCount {
      try entries.append(Entry(reader: &reader, metadata: metadata))
    }
    let padding = (alignment - reader.offset % alignment) % alignment
    _ = try reader.take(padding)
    var previousEnd = 0
    var result = [Tensor]()
    var names = Set<String>()
    for entry in entries.sorted(by: { $0.offset < $1.offset }) {
      let available = reader.bytes.count - reader.offset
      guard names.insert(entry.name).inserted, entry.offset >= previousEnd,
        entry.offset.isMultiple(of: alignment), entry.offset <= available,
        entry.length <= available - entry.offset
      else { throw GGUFError("Invalid or duplicate tensor \(entry.name).") }
      let start = reader.offset + entry.offset
      result.append(
        Tensor(
          name: entry.name,
          shape: entry.shape,
          storage: entry.storage,
          range: start..<(start + entry.length)))
      previousEnd = entry.offset + entry.length
    }
    tensors = result
  }

  public static func integer(_ key: String, in metadata: [String: Value]) -> Int? {
    guard case .integer(let value) = metadata[key] else { return nil }
    return value
  }

  public static func remainingShards(first url: URL, metadata: [String: Value]) throws -> [URL] {
    let count = integer("split.count", in: metadata) ?? 1
    guard (1...maximumParts).contains(count) else { throw GGUFError("Invalid shard count.") }
    guard count > 1 else { return [] }
    let name = url.deletingPathExtension().lastPathComponent
    let suffix = String(format: "-00001-of-%05d", count)
    guard name.hasSuffix(suffix) else {
      throw GGUFError("Select the first shard ending in \(suffix).gguf.")
    }
    return (1..<count).map { index in
      let part = String(format: "-%05d-of-%05d", index + 1, count)
      let file = "\(name.dropLast(suffix.count))\(part).\(url.pathExtension)"
      return url.deletingLastPathComponent().appendingPathComponent(file)
    }
  }
}

// MARK: - GGUFHeader.Entry

extension GGUFHeader {
  private struct Entry {
    let name: String
    let shape: [Int]
    let storage: GGUFStorage
    let offset: Int
    let length: Int

    init(reader: inout GGUFReader, metadata: [String: Value]) throws {
      name = try reader.string()
      let rank = try reader.read(UInt32.self)
      let imageRank: UInt32 = 4
      if rank == imageRank {
        guard case .text("clip") = metadata["general.architecture"],
          name == "v.patch_embd.weight" || name == "v.patch_embd.weight.1"
        else { throw GGUFError("Unexpected rank-four tensor \(name).") }
      } else if !(1..<imageRank).contains(rank) {
        throw GGUFError("Invalid rank for \(name).")
      }
      var dimensions = [Int]()
      for _ in 0..<rank {
        let dimension = try reader.size()
        guard dimension > 0, dimension <= Int32.max else {
          throw GGUFError("Invalid dimension for \(name).")
        }
        dimensions.insert(dimension, at: 0)
      }
      shape = dimensions
      let type = try reader.read(UInt32.self)
      guard let encoding = GGUFStorage(rawValue: type) else {
        throw GGUFError("Unsupported tensor type \(type) in \(name).")
      }
      storage = encoding
      offset = try reader.size()
      length = try storage.byteCount(shape)
    }
  }
}
