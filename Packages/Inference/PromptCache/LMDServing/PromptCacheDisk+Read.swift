//
//  PromptCacheDisk+Read.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "PromptCacheDiskRead")

// MARK: - PromptCacheDisk

extension PromptCacheDisk {
  private struct Feature: Decodable {
    let shape: [Int]
    let dtype: String
    let offsets: [UInt64]

    enum CodingKeys: String, CodingKey {
      case shape, dtype
      case offsets = "data_offsets"
    }

    func valid(for record: Record, payloadBytes: UInt64) -> Bool {
      let endpoints = 2
      let widthAxis = 2
      guard record.validFeatureShape(shape), ["F16", "BF16", "F32"].contains(dtype),
        offsets.count == endpoints, offsets[0] < offsets[1], offsets[1] <= payloadBytes
      else { return false }
      let stride = dtype == "F32" ? MemoryLayout<Float>.stride : MemoryLayout<Float16>.stride
      let rowBytes = UInt64(shape[widthAxis]) * UInt64(stride)
      let size = offsets[1] - offsets[0]
      return size.isMultiple(of: rowBytes) && size / rowBytes == UInt64(record.tokens.count)
    }
  }

  private struct Header: Decodable {
    let metadata: [String: String]
    let features: Feature?

    enum CodingKeys: String, CodingKey {
      case metadata = "__metadata__"
      case features
    }
  }

  func header(_ url: URL) throws -> Record {
    let file = try FileHandle(forReadingFrom: url)
    defer {
      do { try file.close() } catch {
        log.error("cache.header_close_failed error=\(error.localizedDescription, privacy: .public)")
      }
    }
    let sizeBytes = MemoryLayout<UInt64>.size
    let maximumHeaderBytes: UInt64 = 100_000_000
    guard let raw = try file.read(upToCount: sizeBytes), raw.count == sizeBytes else {
      throw StoreError.invalidSnapshot
    }
    let size = raw.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    guard size <= maximumHeaderBytes, size <= budget,
      let data = try file.read(upToCount: Int(size)),
      data.count == Int(size)
    else { throw StoreError.invalidSnapshot }
    let parsed = try JSONDecoder().decode(Header.self, from: data)
    guard let encoded = parsed.metadata["prompt"],
      let decoded = Data(base64Encoded: encoded)
    else { throw StoreError.invalidSnapshot }
    let record = try JSONDecoder().decode(Record.self, from: decoded)
    guard record.validBoundaries else { throw StoreError.invalidSnapshot }
    if let features = parsed.features {
      let end = try file.seekToEnd()
      let start = size + UInt64(sizeBytes)
      guard end >= start, features.valid(for: record, payloadBytes: end - start)
      else { throw StoreError.invalidSnapshot }
    } else if record.requiresFeatures {
      throw StoreError.invalidSnapshot
    }
    if record.saltDigest?.hasPrefix(PromptCacheEntry.visionPrefix) == true {
      guard let delta = record.visionDelta, (-record.tokens.count...0).contains(delta),
        Int32(exactly: delta) != nil
      else { throw StoreError.invalidSnapshot }
    }
    try validateBlocks(record)
    return record
  }

  private func validateBlocks(_ record: Record) throws {
    if let blocks = record.blocks {
      let groups = record.blockGroupsV1?.count ?? 1
      guard !blocks.isEmpty, groups > 0, blocks.count.isMultiple(of: groups),
        blocks.count / groups == record.tokens.count / PromptCacheBlock.size,
        blocks.allSatisfy({ $0.wholeMatch(of: #/[a-f0-9]{64}/#) != nil })
      else { throw StoreError.invalidSnapshot }
      if let layout = record.blockGroupsV1 {
        guard layout.allSatisfy({ !$0.isEmpty }), !record.requiresFeatures else {
          throw StoreError.invalidSnapshot
        }
      } else if !record.classes.allSatisfy({ $0 == "simple" }) || !record.checkpoints.isEmpty {
        throw StoreError.invalidSnapshot
      }
    } else if record.blockGroupsV1 != nil {
      throw StoreError.invalidSnapshot
    }
  }

  func read(_ url: URL, record: Record, cache: [KVCache]) throws -> PromptCacheEntry {
    let data = try Data(contentsOf: url, options: .alwaysMapped)
    guard Self.digest(data) == url.deletingPathExtension().lastPathComponent,
      record.classes.count == cache.count, record.metadata.count == cache.count
    else { throw StoreError.invalidSnapshot }
    guard record.recurrentLayout?.codec == recurrentSnapshot.codec,
      (record.stateFormat ?? .fp32) == stateFormat
    else {
      throw StoreError.invalidSnapshot
    }
    var arrays = try MLX.loadArrays(url: url)
    if let layout = record.recurrentLayout {
      try layout.restore(&arrays, keys: record.recurrentKeys, stateFormat: stateFormat)
    }
    let features = arrays.removeValue(forKey: "features")
    guard record.acceptsFeatures(features) else { throw StoreError.invalidSnapshot }
    let nativeMTP: NativeMTPPromptState?
    if record.requiresNativeMTP {
      guard storesNativeMTP, features == nil,
        let hidden = arrays.removeValue(forKey: "mtp.hidden"),
        let keys = arrays.removeValue(forKey: "mtp.keys"),
        let values = arrays.removeValue(forKey: "mtp.values")
      else { throw StoreError.invalidSnapshot }
      nativeMTP = NativeMTPPromptState(assistant: [keys, values], boundaryHidden: hidden)
    } else {
      nativeMTP = nil
    }
    if let blocks = record.blocks {
      try reconstruct(blocks, record: record, cache: cache, arrays: &arrays)
    }
    var reader = TensorReader(record: record, arrays: arrays)
    let states = try reader.states(cache)
    let checkpoints = try reader.checkpoints()
    guard reader.arrays.isEmpty, record.validRecurrentState(states, checkpoints: checkpoints)
    else { throw StoreError.invalidSnapshot }
    var entry = makeEntry(
      record,
      cache: cache,
      states: states,
      checkpoints: checkpoints,
      features: features)
    entry.nativeMTP = nativeMTP
    return entry
  }

  private struct TensorReader {
    let record: Record
    var arrays: [String: MLXArray]

    mutating func tensors(_ prefix: String, count: Int) throws -> [MLXArray] {
      try (0..<count).map { part in
        guard let array = arrays.removeValue(forKey: "\(prefix).\(part)") else {
          throw StoreError.invalidSnapshot
        }
        return array
      }
    }

    mutating func states(_ cache: [KVCache]) throws -> [[MLXArray]] {
      var states: [[MLXArray]] = []
      for (index, layer) in cache.enumerated() {
        let metadata = record.metadata[index]
        if let compressed = CompressedPromptLayer(layer) {
          var count = compressed.tokenTensorCount
          if case .turbo = compressed, arrays["\(index).\(count)"] != nil { count += 1 }
          let packed = try tensors("\(index)", count: count)
          guard compressed.accepts(packed, metadata: metadata, length: record.tokens.count) else {
            throw StoreError.invalidSnapshot
          }
          let restored = try type(of: layer).restore(state: packed, metaState: metadata)
          guard restored.metaState == metadata, restored.offset == record.tokens.count else {
            throw StoreError.invalidSnapshot
          }
          states.append(packed)
          continue
        }
        let recurrent = Recurrent(rawValue: record.classes[index])
        let state = try tensors("\(index)", count: recurrent?.slots ?? PromptTensor.keyValueCount)
        if recurrent == nil {
          try validate(state, layer: layer, metadata: metadata)
        }
        states.append(state)
      }
      return states
    }

    private func validate(_ state: [MLXArray], layer: KVCache, metadata: [String]) throws {
      let offsetIndex = 3
      let minimumRingFields = 5
      guard
        state.allSatisfy({ tensor in
          tensor.ndim == PromptTensor.rank && tensor.dim(0) == 1
            && tensor.dim(PromptTensor.tokenAxis) > 0
        })
      else { throw StoreError.invalidSnapshot }
      if layer is RotatingKVCache {
        guard metadata.prefix(offsetIndex) == layer.metaState.prefix(offsetIndex),
          metadata.count >= minimumRingFields, Int(metadata[offsetIndex]) == record.tokens.count
        else { throw StoreError.invalidSnapshot }
      } else {
        if layer is KVCacheSimple, state[0].dim(1) != state[1].dim(1) {
          throw StoreError.invalidSnapshot
        }
        guard state.allSatisfy({ $0.dim(PromptTensor.tokenAxis) == record.tokens.count }) else {
          throw StoreError.invalidSnapshot
        }
      }
      _ = try type(of: layer).restore(state: state, metaState: metadata)
    }

    mutating func checkpoints() throws -> [RecurrentCheckpoint] {
      var restored: [RecurrentCheckpoint] = []
      for position in record.checkpoints {
        var layers: [Int: [MLXArray]] = [:]
        for index in record.classes.indices {
          guard let kind = Recurrent(rawValue: record.classes[index]) else { continue }
          layers[index] = try tensors("\(position).\(index)", count: kind.slots)
        }
        restored.append(RecurrentCheckpoint(position: position, layers: layers))
      }
      return restored
    }
  }

  private func makeEntry(
    _ record: Record,
    cache: [KVCache],
    states: [[MLXArray]],
    checkpoints: [RecurrentCheckpoint],
    features: MLXArray?
  ) -> PromptCacheEntry {
    var metadata = record.metadata
    if let start = record.replyStart {
      for (index, layer) in cache.enumerated() {
        if let packed = layer as? StoredAttentionCache {
          metadata[index] = packed.metadata(length: start)
        }
      }
    }

    var state = PromptCacheEntry(
      tokens: Array(record.tokens.prefix(record.replyStart ?? record.tokens.count)),
      states: states,
      metaStates: metadata,
      digest: record.saltDigest)
    state.checkpoints = checkpoints
    state.classes = cache.map { ObjectIdentifier(type(of: $0)) }
    state.visionDelta = record.visionDelta
    state.stateFormat = stateFormat
    state.lostPositions = record.lostPositions ?? []
    if let start = record.replyStart {
      let previous = state.checkpoints.popLast()?.layers ?? [:]
      // Copy each feature range so dropping the reply also frees its activation storage.
      var suffix: MLXArray?
      if let features {
        let prompt = features[0..., ..<start, 0...]
        let reply = features[0..., start..., 0...]
        state.features = MLXArray(data: prompt.asData(access: .noCopyIfContiguous))
        suffix = MLXArray(data: reply.asData(access: .noCopyIfContiguous))
      }
      state.reply = ReplyCheckpoint(
        tokens: record.tokens[start...],
        states: states,
        promptCount: start,
        durable: true,
        recurrent: Set(previous.keys),
        features: suffix)
      state.states = states.enumerated().map { index, layer in
        if let base = previous[index] { return base }
        return layer.map { $0[.ellipsis, ..<start, 0...] }
      }
    } else {
      state.features = features
    }
    return state
  }
}
