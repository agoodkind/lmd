//
//  ActiveAttentionStore.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import LMDModels
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "ActiveAttentionStore")

// MARK: - ActiveAttentionStoreError

enum ActiveAttentionStoreError: LocalizedError, Equatable, Sendable {
  case closed
  case invalidGeometry
  case invalidTile
  case io(Int32)
  case quotaExceeded

  var errorDescription: String? {
    switch self {
    case .quotaExceeded: "Active attention storage exceeded the disk quota or available space."
    case .invalidGeometry: "Active attention requires matching floating-point key and value tiles."
    case .invalidTile: "Read a completed attention tile or append the next tile in its layer."
    case .closed: "The request closed its active attention storage."
    case .io(let code): "Active attention storage failed. \(String(cString: strerror(code)))"
    }
  }

  static func posix(_ code: Int32) -> Self {
    code == ENOSPC || code == EDQUOT ? .quotaExceeded : .io(code)
  }
}

// MARK: - ActiveAttentionMetrics

struct ActiveAttentionMetrics: Sendable, Equatable {
  /// Byte counts include successful partial transfers. Tile counts include only complete pairs.
  var bytesRead: Int64 = 0
  var bytesWritten: Int64 = 0
  var readCount: Int64 = 0
  var writeCount: Int64 = 0
  var storedBytes: Int64 = 0
  var peakStoredBytes: Int64 = 0
  /// The largest temporary host buffer. Callers own the returned MLX arrays separately.
  var peakStagingBytes: Int64 = 0
  var failed = false
}

// MARK: - ActiveAttentionQuota

/// Concurrent requests charge a shared disk quota before writing a complete tile.
final class ActiveAttentionQuota: @unchecked Sendable {
  let limit: Int64
  private let lock = NSLock()
  private var reserved: Int64 = 0

  init(limit: Int64) { self.limit = limit }

  func charge(_ amount: Int64) throws {
    try lock.withLock {
      guard amount <= limit - reserved else { throw ActiveAttentionStoreError.quotaExceeded }
      reserved += amount
    }
  }

  func release(_ amount: Int64) {
    lock.withLock { reserved -= amount }
  }
}

// MARK: - ActiveAttentionStore

/// One request owns an append-only file. The lock serializes transfers, shutdown and telemetry.
/// The index retains one byte offset per completed tile and never retains an MLX array.
final class ActiveAttentionStore: ActiveAttentionTileStorage, @unchecked Sendable {
  private static let maxTransferBytes = 4_194_304
  private static let rank = 4
  private static let tokenAxis = 2
  private static let featureAxis = 3
  private static let tensorsPerTile: Int64 = 2
  private static let tileTokens = TiledAttentionCache.tileSize

  private typealias Failure = ActiveAttentionStoreError

  private final class Layer {
    let shape: [Int]
    let dtype: DType
    let bytes: Int
    var offsets = [Int64]()

    init(_ keys: MLXArray, bytes: Int) {
      shape = keys.shape
      dtype = keys.dtype
      self.bytes = bytes
    }
  }

  private let lock = NSLock()
  private var descriptor: Int32
  private var layers = [Int: Layer]()
  private var failure: (any Error)?
  private var counters = ActiveAttentionMetrics()
  private let quota: ActiveAttentionQuota
  private var charged: Int64 = 0
  private var layerBase = 0

  func makeLayers(for model: any LanguageModel & KVCacheDimensionProvider) -> [KVCache] {
    TiledAttentionCache.layers(for: model, storage: self)
  }

  func allocateLayers(_ count: Int) -> Int {
    lock.withLock {
      defer { layerBase += count }
      return layerBase
    }
  }

  func tileBytes(kvHeads: Int, headDim: Int, dtype: DType) throws -> Int64 {
    guard kvHeads > 0, headDim > 0, [.float16, .bfloat16, .float32].contains(dtype) else {
      throw Failure.invalidGeometry
    }
    let (rows, overflow) = Int64(kvHeads).multipliedReportingOverflow(by: Int64(Self.tileTokens))
    let (elements, tooWide) = rows.multipliedReportingOverflow(by: Int64(headDim))
    guard !overflow, !tooWide, elements <= Int64(Int32.max) else { throw Failure.invalidGeometry }
    return elements * Int64(dtype.size) * Self.tensorsPerTile
  }

  init(directory: URL, quota: ActiveAttentionQuota) throws {
    try Task.checkCancellation()
    guard quota.limit > 0 else { throw Failure.quotaExceeded }
    guard directory.isFileURL, !directory.path.utf8.contains(0) else { throw Failure.io(EINVAL) }
    var path = Array(directory.appendingPathComponent("mlx-active-kv-XXXXXX").path.utf8CString)
    let fd = mkostemp(&path, O_CLOEXEC)
    guard fd >= 0 else { throw Failure.posix(errno) }
    do {
      while unlink(path) != 0 {
        let code = errno
        if code != EINTR { throw Failure.posix(code) }
      }
      guard fchmod(fd, 0o600) == 0, fcntl(fd, F_NOCACHE, 1) == 0 else {
        throw Failure.posix(errno)
      }
    } catch {
      _ = Darwin.close(fd)
      throw error
    }
    self.quota = quota
    self.descriptor = fd
    log.debug("attention.opened quota=\(quota.limit, privacy: .public)")
  }

  deinit { close() }

  var failed: Bool { lock.withLock { failure != nil } }

  func metrics() -> ActiveAttentionMetrics { lock.withLock { counters } }

  /// The caller checks this after a nonthrowing attention operation and before publishing output.
  func check() throws {
    if let error = lock.withLock({ failure }) { throw error }
    try Task.checkCancellation()
  }

  /// Check the descriptor before a forward, even if this step only needs resident rows.
  func checkOpen() throws {
    try access { _ in () }
  }

  private func shutdown(_ error: (any Error)? = nil) {
    if failure == nil { failure = error }
    if descriptor >= 0 {
      if Darwin.close(descriptor) != 0, failure == nil { failure = Failure.posix(errno) }
      descriptor = -1
      log.debug("attention.closed bytes=\(self.charged, privacy: .public)")
      layers.removeAll()
      quota.release(charged)
      charged = 0
      counters.storedBytes = 0
    }
    counters.failed = failure != nil
  }

  func recordFailure(_ error: any Error) {
    lock.withLock { shutdown(error) }
  }

  func close() {
    lock.withLock { shutdown() }
  }

  private func access<T>(_ body: (Int32) throws -> T) throws -> T {
    try lock.withLock {
      if let failure { throw failure }
      guard descriptor >= 0 else { throw Failure.closed }
      do {
        try Task.checkCancellation()
        return try body(descriptor)
      } catch {
        shutdown(error)
        throw error
      }
    }
  }

  /// Bound each syscall and check cancellation between partial transfers.
  private func transfer(
    bytes: Int,
    offset: Int64,
    writing: Bool,
    _ operation: (Int, Int, Int64) -> Int
  ) throws {
    var done = 0
    while done < bytes {
      try Task.checkCancellation()
      let count = min(bytes - done, Self.maxTransferBytes)
      let result = operation(done, count, offset + Int64(done))
      if result < 0 {
        let code = errno
        if code == EINTR { continue }
        throw Failure.posix(code)
      }
      guard result > 0, result <= count else { throw Failure.io(EIO) }
      done += result
      if writing {
        // The whole tile passed the quota check before either tensor was written.
        counters.bytesWritten += Int64(result)
        counters.storedBytes += Int64(result)
        counters.peakStoredBytes = max(counters.peakStoredBytes, counters.storedBytes)
      } else {
        let (total, overflow) = counters.bytesRead.addingReportingOverflow(Int64(result))
        guard !overflow else { throw Failure.io(EOVERFLOW) }
        counters.bytesRead = total
      }
    }
  }

  private func store(_ tensor: MLXArray, bytes: Int, fd: Int32) throws {
    try Task.checkCancellation()
    try checkedEval(tensor)
    counters.peakStagingBytes = max(counters.peakStagingBytes, Int64(bytes))
    let data = tensor.asData(access: .copy).data
    guard data.count == bytes else { throw Failure.invalidGeometry }
    try data.withUnsafeBytes { source in
      guard let base = source.baseAddress else { throw Failure.invalidGeometry }
      let offset = counters.storedBytes
      try transfer(bytes: bytes, offset: offset, writing: true) { done, count, position in
        Darwin.pwrite(fd, base.advanced(by: done), count, position)
      }
    }
  }

  func write(layer: Int, tile: Int, keys: MLXArray, values: MLXArray) throws {
    try access { fd in
      guard layer >= 0, tile >= 0, tile == (layers[layer]?.offsets.count ?? 0) else {
        throw Failure.invalidTile
      }
      guard keys.ndim == Self.rank, keys.dim(0) == 1, keys.dim(Self.tokenAxis) == Self.tileTokens,
        keys.shape == values.shape, keys.dtype == values.dtype
      else { throw Failure.invalidGeometry }
      let bytes = try tileBytes(
        kvHeads: keys.dim(1), headDim: keys.dim(Self.featureAxis), dtype: keys.dtype)
      let entry = layers[layer] ?? Layer(keys, bytes: Int(bytes / Self.tensorsPerTile))
      guard entry.shape == keys.shape, entry.dtype == keys.dtype else {
        throw Failure.invalidGeometry
      }
      let offset = counters.storedBytes
      try quota.charge(bytes)
      charged += bytes
      try store(keys, bytes: entry.bytes, fd: fd)
      try store(values, bytes: entry.bytes, fd: fd)
      try Task.checkCancellation()
      entry.offsets.append(offset)
      layers[layer] = entry
      counters.writeCount += 1
    }
  }

  private func load(_ entry: Layer, offset: Int64, fd: Int32) throws -> MLXArray {
    counters.peakStagingBytes = max(counters.peakStagingBytes, Int64(entry.bytes))
    var data = Data(count: entry.bytes)
    try data.withUnsafeMutableBytes { target in
      guard let base = target.baseAddress else { throw Failure.invalidGeometry }
      try transfer(bytes: entry.bytes, offset: offset, writing: false) { done, count, position in
        Darwin.pread(fd, base.advanced(by: done), count, position)
      }
    }
    return MLXArray(data, entry.shape, dtype: entry.dtype)
  }

  func read(layer: Int, tile: Int) throws -> (keys: MLXArray, values: MLXArray) {
    try access { fd in
      guard let entry = layers[layer], entry.offsets.indices.contains(tile) else {
        throw Failure.invalidTile
      }
      let offset = entry.offsets[tile]
      let keys = try load(entry, offset: offset, fd: fd)
      let values = try load(entry, offset: offset + Int64(entry.bytes), fd: fd)
      try Task.checkCancellation()
      counters.readCount += 1
      return (keys, values)
    }
  }
}
