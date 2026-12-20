//
//  PromptCacheDisk+Blocks.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "PromptCacheDiskBlocks")

// MARK: - PromptCacheDisk

extension PromptCacheDisk {
  private static let blockTokenAxis = PromptTensor.tokenAxis + 1
  private static let attentionRanks = 3...4
  private static let blockRanks = 4...5

  // Only these arrays have token rows on axis 2. Keep recurrent state, checkpoints,
  // their quantization scales and TurboQuant's calibration vector in the manifest.
  private func attentionKeys(_ cache: [KVCache]) -> [String]? {
    var keys = [String]()
    for (index, layer) in cache.enumerated() where !layer.recurrentPromptState {
      let count: Int
      if let packed = CompressedPromptLayer(layer) {
        count = packed.tokenTensorCount
      } else if type(of: layer) == KVCacheSimple.self {
        count = PromptTensor.keyValueCount
      } else {
        return nil
      }
      for part in 0..<count { keys.append("\(index).\(part)") }
    }
    return keys.isEmpty ? nil : keys
  }

  private func blockURL(_ id: String) -> URL {
    directory.appendingPathComponent("\(id).block.safetensors")
  }

  // Bind every block to the preceding block, model version, tenant and exact token sequence.
  private func scope(_ record: Record, preceding: String, start: Int, group: String) throws
    -> String
  {
    let ids = record.tokens[start..<(start + PromptCacheBlock.size)]
    var data = Data("\(record.fingerprint):\(record.saltDigest ?? ""):\(group)\(preceding):".utf8)
    data.append(try JSONEncoder().encode(Array(ids)))
    return Self.digest(data)
  }

  private func groupScope(_ record: Record, keys: [String]) throws -> String {
    guard record.blockGroupsV1 != nil else { return "" }
    let layout = try JSONEncoder().encode([record.classes, keys])
    return "group-v1:\(Self.digest(layout)):"
  }

  func split(_ arrays: inout [String: MLXArray], record: inout Record, cache: [KVCache]) throws {
    guard let keys = attentionKeys(cache) else { return }
    struct Layout: Hashable {
      let shape: [Int]
      let dtype: DType
    }
    var indices = [Layout: Int]()
    var groups = [[String]]()
    // Preserve layer order. Stacking different types would promote packed values.
    for key in keys {
      guard let tensor = arrays[key], Self.attentionRanks.contains(tensor.ndim),
        tensor.dim(0) == 1, tensor.dim(PromptTensor.tokenAxis) == record.tokens.count
      else { return }
      let layout = Layout(shape: tensor.shape, dtype: tensor.dtype)
      let index = indices[layout] ?? groups.count
      if index == groups.count {
        groups.append([])
        indices[layout] = index
      }
      groups[index].append(key)
    }
    if groups.count > 1 || !record.classes.allSatisfy({ $0 == "simple" }) {
      record.blockGroupsV1 = groups
    }
    let width = PromptCacheBlock.size
    var ids: [String] = []
    for (index, group) in groups.enumerated() {
      let identity = try groupScope(record, keys: group)
      let tensors = group.compactMap { arrays.removeValue(forKey: $0) }
      var start = 0
      var previous = ""
      while start <= record.tokens.count - width {
        let range = start..<(start + width)
        let scopeID = try scope(record, preceding: previous, start: start, group: identity)
        let kv = stacked(tensors.map { $0[0..., 0..., range] })
        let data = try MLX.saveToData(arrays: ["kv": kv], metadata: ["scope": scopeID])
        let id = Self.digest(data)
        try install(data, at: blockURL(id))
        ids.append(id)
        previous = id
        start += width
      }
      if start < record.tokens.count {
        let key = record.blockGroupsV1 == nil ? "tail" : "tail.\(index)"
        arrays[key] = stacked(tensors.map { $0[0..., 0..., start...] })
      }
    }
    record.blocks = ids
    if arrays.isEmpty { arrays["end"] = MLXArray(Int32(0)) }
  }

  private func install(_ data: Data, at url: URL) throws {
    let manager = FileManager.default
    if manager.fileExists(atPath: url.path) {
      let attributes = try manager.attributesOfItem(atPath: url.path)
      guard attributes[.type] as? FileAttributeType == .typeRegular else {
        throw StoreError.invalidSnapshot
      }
      if try Data(contentsOf: url, options: .alwaysMapped) == data { return }
    }
    let temporary = directory.appendingPathComponent(".\(UUID()).safetensors")
    guard
      manager.createFile(
        atPath: temporary.path, contents: data, attributes: [.posixPermissions: 0o600])
    else { throw CocoaError(.fileWriteUnknown) }
    guard rename(temporary.path, url.path) == 0 else {
      try manager.removeItem(at: temporary)
      log.error("cache.block_install_failed id=\(url.lastPathComponent, privacy: .public)")
      throw CocoaError(.fileWriteUnknown)
    }
    log.debug("cache.block_installed bytes=\(data.count, privacy: .public)")
  }

  private func readBlock(_ id: String, expected: String) throws -> MLXArray {
    let url = blockURL(id)
    let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
    guard attributes[.type] as? FileAttributeType == .typeRegular,
      let size = attributes[.size] as? NSNumber, size.int64Value <= budget
    else { throw StoreError.invalidSnapshot }
    let data = try Data(contentsOf: url, options: .alwaysMapped)
    guard Self.digest(data) == id else {
      discard(url, error: StoreError.invalidSnapshot)
      throw StoreError.invalidSnapshot
    }
    let (arrays, metadata) = try MLX.loadArraysAndMetadata(data: data)
    guard metadata["scope"] == expected, arrays.count == 1, let kv = arrays["kv"] else {
      throw StoreError.invalidSnapshot
    }
    return kv
  }

  private func groupBlocks(
    _ ids: ArraySlice<String>, record: Record, group: [String]
  ) throws -> [MLXArray] {
    let width = PromptCacheBlock.size
    let identity = try groupScope(record, keys: group)
    var pieces: [MLXArray] = []
    var previous = ""
    for (step, id) in ids.enumerated() {
      let expected = try scope(record, preceding: previous, start: step * width, group: identity)
      let block = try readBlock(id, expected: expected)
      guard Self.blockRanks.contains(block.ndim), block.dim(0) == group.count,
        block.dim(1) == 1, block.dim(Self.blockTokenAxis) == width
      else { throw StoreError.invalidSnapshot }
      if let first = pieces.first, first.shape != block.shape || first.dtype != block.dtype {
        throw StoreError.invalidSnapshot
      }
      pieces.append(block)
      previous = id
    }
    return pieces
  }

  func reconstruct(
    _ ids: [String], record: Record, cache: [KVCache], arrays: inout [String: MLXArray]
  ) throws {
    guard let keys = attentionKeys(cache) else { throw StoreError.invalidSnapshot }
    let groups = record.blockGroupsV1 ?? [keys]
    let storedKeys = groups.flatMap(\.self)
    guard storedKeys.count == keys.count, Set(storedKeys) == Set(keys) else {
      throw StoreError.invalidSnapshot
    }
    let width = PromptCacheBlock.size
    let count = record.tokens.count / width
    let remainder = record.tokens.count % width
    if remainder == 0, arrays.count == 1, arrays["end"] != nil { arrays.removeValue(forKey: "end") }

    for (index, group) in groups.enumerated() {
      let start = index * count
      var pieces = try groupBlocks(ids[start..<(start + count)], record: record, group: group)
      guard let first = pieces.first else { throw StoreError.invalidSnapshot }
      if remainder > 0 {
        var shape = first.shape
        shape[Self.blockTokenAxis] = remainder
        let key = record.blockGroupsV1 == nil ? "tail" : "tail.\(index)"
        guard let last = arrays.removeValue(forKey: key), last.shape == shape,
          last.dtype == first.dtype
        else { throw StoreError.invalidSnapshot }
        pieces.append(last)
      }
      for (part, key) in group.enumerated() {
        guard arrays[key] == nil else { throw StoreError.invalidSnapshot }
        arrays[key] = concatenated(pieces.map { $0[part] }, axis: PromptTensor.tokenAxis)
      }
    }
  }
}
