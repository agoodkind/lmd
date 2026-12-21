//
//  GGUFRowCache.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import MLX

extension GGUFArchive.Tensor {
  var rowDtype: DType {
    switch rowPrecision {
    case .bfloat16: .bfloat16
    case .float16: .float16
    case .float32: .float32
    }
  }
}

// MARK: - GGUFRowCache

/// Decode only requested rows and reserve hits before recycling cache slots.
public final class GGUFRowCache {
  private let tensor: GGUFArchive.Tensor
  private let lock = NSLock()
  private var owner: [Int]
  private var slots: [Int: Int] = [:]
  private var nextSlot = 0

  public init(_ tensor: GGUFArchive.Tensor) {
    self.tensor = tensor
    owner = Array(repeating: -1, count: tensor.rowCapacity)
  }

  public func makeBuffer() -> MLXArray {
    MLXArray.zeros([tensor.rowCapacity, tensor.shape[1]], dtype: tensor.rowDtype)
  }

  public var shape: (Int, Int) { (tensor.shape[0], tensor.shape[1]) }

  public func indices(_ tokens: MLXArray) throws -> [Int] {
    guard tokens.dtype.isInteger else { throw GGUFError("Embedding IDs must be integers.") }
    let count = tensor.shape[0]
    let lower = tokens.dtype.isSignedInteger ? -count : 0
    return try tokens.asArray(Int.self).map { id in
      // MLX counts signed negative indices from the end of a table.
      guard id >= lower, id < count else {
        throw GGUFError("An embedding ID falls outside the table of \(count) rows.")
      }
      return id < 0 ? id + count : id
    }
  }

  public func rows(
    _ tokens: MLXArray,
    in weight: MLXArray,
    dequantized transform: (MLXArray) -> MLXArray
  ) throws -> MLXArray {
    let ids = try indices(tokens)
    let output = tokens.shape + [shape.1]
    guard !ids.isEmpty else { return MLXArray.zeros(output, dtype: tensor.rowDtype) }
    return try lock.withLock {
      var pieces: [MLXArray] = []
      for start in stride(from: 0, to: ids.count, by: tensor.rowCapacity) {
        let end = min(start + tensor.rowCapacity, ids.count)
        pieces.append(try lookup(ids[start..<end], in: weight, transform: transform))
      }
      let combined = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
      return combined.reshaped(output)
    }
  }

  private func lookup(
    _ ids: ArraySlice<Int>,
    in weight: MLXArray,
    transform: (MLXArray) -> MLXArray
  ) throws -> MLXArray {
    // Reserve hits before eviction. Each chunk fits in the cache.
    var pinned = Set(ids.compactMap { slots[$0] })
    var writes = [Int]()
    var pending = [Int: Int]()
    var cursor = nextSlot
    var bytes = Data()
    let stride = tensor.data.count / tensor.shape[0]
    for id in ids where slots[id] == nil && pending[id] == nil {
      if writes.isEmpty { bytes.reserveCapacity(ids.count * stride) }
      while pinned.contains(cursor) { cursor = (cursor + 1) % owner.count }
      pending[id] = cursor
      pinned.insert(cursor)
      writes.append(cursor)
      cursor = (cursor + 1) % owner.count
      let offset = tensor.data.startIndex + id * stride
      bytes.append(tensor.data[offset..<offset + stride])
    }
    let selected = try MLXArray(
      ids.map { id in
        guard let slot = pending[id] ?? slots[id] else {
          throw GGUFError("Missing embedding slot for row \(id).")
        }
        return slot
      })
    if writes.isEmpty {
      let result = weight[selected]
      try checkedEval(result)
      return result
    }

    // Cancellation belongs at the caller's prompt and token boundaries. Commit the
    // storage and its index together only after MLX evaluates the new rows.
    let updated = weight[0..., 0...]
    updated[MLXArray(writes)] = try decode(bytes, count: writes.count, transform: transform)
    let result = updated[selected]
    try checkedEval(updated, result)
    weight._updateInternal(updated)
    for (id, slot) in pending {
      slots[owner[slot]] = nil
      owner[slot] = id
      slots[id] = slot
    }
    nextSlot = cursor
    return result
  }

  private func decode(
    _ data: Data,
    count: Int,
    transform: (MLXArray) -> MLXArray
  ) throws -> MLXArray {
    let batch = GGUFArchive.Tensor(
      shape: [count, tensor.shape[1]],
      storage: tensor.storage,
      data: data)
    var weights = [String: MLXArray]()
    // The caller checks cancellation between tokens. This nonthrowing lookup must finish the row update.
    let bits = try batch.materialize(
      path: "row",
      into: &weights,
      useMetal: false
    ) { () }
    guard let values = weights["row.weight"] else {
      throw GGUFError("The row decoder did not produce embedding values.")
    }
    guard let bits else { return values }
    guard let scales = weights["row.scales"], let biases = weights["row.biases"] else {
      throw GGUFError("The row decoder omitted affine scales or biases.")
    }
    let decoded = dequantized(
      values,
      scales: scales,
      biases: biases,
      groupSize: GGUFBlocks.groupSize,
      bits: bits,
      mode: .affine)
    return transform(decoded)
  }
}
