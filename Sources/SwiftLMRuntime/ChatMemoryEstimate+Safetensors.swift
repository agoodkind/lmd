//
//  ChatMemoryEstimate+Safetensors.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation

extension ChatMemoryEstimate {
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
