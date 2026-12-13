//
//  ClusterFrame.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation

private let log = AppLogger.logger(category: "ClusterFrame")

public enum ClusterFrame {
  public static let prefixSize = MemoryLayout<UInt64>.size
  private static let maximumBytes = 536_870_912

  public static func prefix(for count: Int) throws -> Data {
    let size = try checkedSize(count)
    return withUnsafeBytes(of: UInt64(size).bigEndian) { Data($0) }
  }

  public static func length(from prefix: Data) throws -> Int {
    guard prefix.count == prefixSize else {
      throw LayerPartitionRequest.PlanningError.invalid("Incomplete worker frame prefix.")
    }
    let size = prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    return try checkedSize(Int(clamping: UInt64(bigEndian: size)))
  }

  private static func checkedSize(_ size: Int) throws -> Int {
    guard size > 0, size <= maximumBytes else {
      throw LayerPartitionRequest.PlanningError.invalid(
        "Worker frames must contain between 1 byte and 512 MiB. Shorten the prompt.")
    }
    return size
  }
}

// MARK: - ClusterCheckpoint

public enum ClusterCheckpoint {
  /// Hash each mapping in bounded slices, then give the tensor loader that same mapping.
  public static func digest(
    configuration: Data,
    shards: [URL],
    generationConfiguration: Data? = nil,
    mapShard: (URL) throws -> Data,
    loadShard: (Data) throws -> Void
  ) throws -> Data {
    let chunkSize = 1_048_576
    return try digest(
      configuration: configuration, shards: shards, generationConfiguration: generationConfiguration
    ) { file, update in
      try Task.checkCancellation()
      let mapped = try mapShard(file)
      var start = mapped.startIndex
      while start < mapped.endIndex {
        try Task.checkCancellation()
        let end = start + min(chunkSize, mapped.endIndex - start)
        update(mapped[start..<end])
        start = end
      }
      try Task.checkCancellation()
      try loadShard(mapped)
    }
  }

  /// Compare the complete checkpoint before the coordinator sends the prompt.
  public static func digest(
    configuration: Data,
    shards: [URL],
    generationConfiguration: Data? = nil,
    read: (URL, (Data) -> Void) throws -> Void
  ) throws -> Data {
    var hash = SHA256()
    hash.update(data: Data(SHA256.hash(data: configuration)))
    if let generationConfiguration {
      hash.update(data: Data(SHA256.hash(data: generationConfiguration)))
    }
    for shard in shards.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
      var contents = SHA256()
      try read(shard) { contents.update(data: $0) }
      hash.update(data: Data(shard.lastPathComponent.utf8))
      hash.update(data: Data([0]))
      hash.update(data: Data(contents.finalize()))
    }
    log.debug("cluster.checkpoint_hashed shards=\(shards.count, privacy: .public)")
    return Data(hash.finalize())
  }

  /// A local worker already compares its checkpoint with the other workers at startup.
  public static func verify(
    worker: Data, hasLocalWorker: Bool, coordinator: () throws -> Data
  ) throws {
    guard !hasLocalWorker else { return }
    guard try coordinator() == worker else {
      throw LayerPartitionRequest.PlanningError.invalid(
        "The SSH workers and coordinator must use identical weights and configuration files.")
    }
  }
}
