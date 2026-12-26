//
//  ChatMemoryEstimate+Safetensors.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "SafetensorMemory")

extension ChatMemoryEstimate {
  private static let maximumHeaderBytes = 100_000_000

  static func safetensorSizes(
    in directory: URL,
    validate: ((String, String?, [Int]?, Int64) throws -> Void)? = nil,
    observe: ((String, String?) -> Void)? = nil
  ) throws -> [String: Int64] {
    try safetensorSizes(files: weightFiles(in: directory), validate: validate, observe: observe)
  }

  static func safetensorSizes(
    files: [URL],
    validate: ((String, String?, [Int]?, Int64) throws -> Void)? = nil,
    observe: ((String, String?) -> Void)? = nil
  ) throws -> [String: Int64] {
    var sizes: [String: Int64] = [:]
    for file in files {
      let shard = try safetensorHeader(file)
      let fields = try JSONDecoder().decode([String: TensorSpan].self, from: shard.data)
      let tensors = fields.compactMapValues(\.range).sorted { left, right in
        (left.value.lowerBound, left.value.upperBound)
          < (right.value.lowerBound, right.value.upperBound)
      }
      var cursor: Int64 = 0
      for (name, range) in tensors {
        guard sizes[name] == nil else { throw EstimationError.invalid("Duplicate weight \(name).") }
        guard range.lowerBound == cursor else {
          throw EstimationError.invalid("Invalid safetensors layout at \(name).")
        }
        sizes[name] = range.upperBound - cursor
        try validate?(name, fields[name]?.dtype, fields[name]?.shape, range.upperBound - cursor)
        observe?(name, fields[name]?.dtype)
        cursor = range.upperBound
      }
      guard cursor == shard.payloadBytes else {
        throw EstimationError.invalid("The safetensors payload size does not match its header.")
      }
    }
    return sizes
  }

  static func safetensorHeader(_ file: URL) throws -> (data: Data, payloadBytes: UInt64) {
    try Task.checkCancellation()
    let handle = try FileHandle(forReadingFrom: file)
    defer {
      do {
        try handle.close()
      } catch {
        log.error("memory.header_close_failed path=\(file.path, privacy: .public)")
      }
    }
    let prefixSize = MemoryLayout<UInt64>.size
    guard let prefix = try handle.read(upToCount: prefixSize) else {
      throw EstimationError.invalid("Missing safetensors length in \(file.lastPathComponent).")
    }
    guard prefix.count == prefixSize else {
      throw EstimationError.invalid("Missing safetensors length prefix.")
    }
    let raw = prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    let size = UInt64(littleEndian: raw)
    guard size > 0, size <= maximumHeaderBytes else {
      throw EstimationError.invalid("Invalid safetensors header length.")
    }
    let length = Int(size)
    let end = try handle.seekToEnd()
    let start = UInt64(prefixSize + length)
    guard end >= start else { throw EstimationError.invalid("Truncated safetensors header.") }
    try handle.seek(toOffset: UInt64(prefixSize))
    guard let header = try handle.read(upToCount: length), header.count == length else {
      throw EstimationError.invalid("Incomplete safetensors header.")
    }
    return (header, end - start)
  }

  private struct TensorSpan: Decodable {
    let range: Range<Int64>?
    let dtype: String?
    let shape: [Int]?

    enum CodingKeys: String, CodingKey {
      case offsets = "data_offsets"
      case dtype
      case shape
    }

    init(from decoder: Decoder) throws {
      if decoder.codingPath.last?.stringValue == "__metadata__" {
        range = nil
        dtype = nil
        shape = nil
        return
      }
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      dtype = try fields.decodeIfPresent(String.self, forKey: .dtype)
      shape = try fields.decodeIfPresent([Int].self, forKey: .shape)
      let offsets = try fields.decode([Int64].self, forKey: .offsets)
      let endpoints = 2
      guard offsets.count == endpoints, offsets[0] >= 0, offsets[1] >= offsets[0] else {
        throw EstimationError.invalid("Invalid safetensors offsets.")
      }
      if offsets[0] == offsets[1] {
        guard let shape, shape.contains(0), shape.allSatisfy({ $0 >= 0 }) else {
          throw EstimationError.invalid("A zero-byte tensor requires an empty dimension.")
        }
      }
      range = offsets[0]..<offsets[1]
    }
  }

  // Match MLXLMCommon's automatic selection. Some quantized checkpoints retain
  // the source model's index even though they use different shard filenames.
  private static func weightFiles(in directory: URL) throws -> [URL] {
    struct Index: Decodable {
      let weightMap: [String: String]

      enum CodingKeys: String, CodingKey {
        case weightMap = "weight_map"
      }
    }

    let manager = FileManager.default
    let index = directory.appendingPathComponent("model.safetensors.index.json")
    if manager.fileExists(atPath: index.path) {
      let files = try JSONDecoder().decode(Index.self, from: Data(contentsOf: index))
      let shards = try Set(files.weightMap.values).sorted().map { path in
        guard path.hasSuffix(".safetensors"), !path.contains("\0"),
          path.components(separatedBy: "/").allSatisfy({ !$0.isEmpty && $0 != ".." })
        else { throw EstimationError.invalid("Use a local safetensors shard path.") }
        return directory.appendingPathComponent(path).standardizedFileURL
      }
      if !shards.isEmpty, shards.allSatisfy({ manager.fileExists(atPath: $0.path) }) {
        return Array(Set(shards))
      }
    }

    let files = try manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
      .filter { $0.pathExtension == "safetensors" }
    for prefix in ["model", "weight"] {
      let selected = files.filter { $0.lastPathComponent.hasPrefix(prefix) }
      if !selected.isEmpty { return selected }
    }
    return files
  }
}
