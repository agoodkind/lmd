//
//  GGUFArchive.Tensor+Materialization.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import MLX

// MARK: - GGUFArchive.Tensor

extension GGUFArchive.Tensor {
  public func materialize(
    path: String,
    into weights: inout [String: MLXArray],
    useMetal: Bool = true,
    checkCancellation: () throws -> Void = { try Task.checkCancellation() }
  ) throws -> Int? {
    try checkCancellation()
    if useMetal, Device.defaultDevice().deviceType == .gpu,
      [.q4K, .q5K, .q6K].contains(storage)
    {
      return try materializeKBlocks(path: path, into: &weights)
    }
    let key = path.hasSuffix(".bias") ? path : "\(path).weight"
    switch storage {
    case .f32: weights[key] = MLXArray(data, shape, dtype: .float32)
    case .f16: weights[key] = MLXArray(data, shape, dtype: .float16)
    case .bf16: weights[key] = MLXArray(data, shape, dtype: .bfloat16)
    default:
      switch try storage.decode(data, checkCancellation: checkCancellation) {
      case .float(let values):
        weights[key] = MLXArray(values, shape)
      case .half(let values):
        weights[key] = MLXArray(values, shape)
      case .affine(let packed):
        let dimensions = affineShape(bits: packed.bits)
        weights[key] = MLXArray(Data(packed.bytes), dimensions.words, dtype: .uint32)
        weights["\(path).scales"] = MLXArray(packed.scales, dimensions.groups)
        weights["\(path).biases"] = MLXArray(packed.biases, dimensions.groups)
        return packed.bits
      }
    }
    return nil
  }

  private func affineShape(bits: Int) -> (groups: [Int], words: [Int]) {
    var groups = shape
    groups[shape.count - 1] /= GGUFBlocks.groupSize
    var words = groups
    words[shape.count - 1] *= bits
    return (groups, words)
  }

  // A batch of 16,384 blocks produces at most 8 MiB of decoded weights.
  private func materializeKBlocks(
    path: String, into weights: inout [String: MLXArray]
  ) throws -> Int? {
    let batchSize = GGUFBlocks.batch
    guard try storage.byteCount(shape) == data.count,
      [.q4K, .q5K, .q6K].contains(storage)
    else { throw GGUFError("Invalid K block tensor for \(path).") }
    let stride = storage.block.bytes
    let count = data.count / stride
    let bits = storage.affineBits
    var output: [MLXArray] = []
    var buffers: [BlockBuffer] = []
    for first in Swift.stride(from: 0, to: count, by: batchSize) {
      try Task.checkCancellation()
      let length = min(count - first, batchSize)
      let start = data.startIndex + first * stride
      let input = MLXArray(
        data[start..<start + length * stride],
        [length, stride],
        dtype: .uint8)
      let chunk =
        storage == .q6K
        ? [GGUFBlocks.sixBit(input)] : GGUFBlocks.affine(input, fourBit: storage == .q4K)
      eval(chunk)
      if length == count {
        output = chunk
      } else {
        if first == 0 {
          buffers = try chunk.map { try BlockBuffer(rows: count, like: $0) }
        }
        for (buffer, array) in zip(buffers, chunk) {
          try buffer.append(array)
        }
      }
    }
    if !buffers.isEmpty { output = try buffers.map { try $0.result() } }

    guard let bits else {
      weights["\(path).weight"] = output[0].reshaped(shape)
      return nil
    }
    let (groups, words) = affineShape(bits: bits)
    let biasIndex = 2
    weights["\(path).weight"] = output[0].reshaped(words)
    weights["\(path).scales"] = output[1].reshaped(groups)
    weights["\(path).biases"] = output[biasIndex].reshaped(groups)
    return bits
  }

  private final class BlockBuffer {
    // Write each decoded batch once. A Metal slice update can copy the entire matrix.
    private let pointer: UnsafeMutableRawPointer
    private let rows: Int
    private let columns: Int
    private let alignedRows: Int
    private let dtype: DType
    private var remaining: UnsafeMutableRawBufferPointer

    init(rows: Int, like array: MLXArray) throws {
      let rowBytes = array.nbytes / array.dim(0)
      let page = Int(getpagesize())
      guard rowBytes > 0, page.isMultiple(of: rowBytes) else {
        throw GGUFError("A GGUF block must fit evenly into one page.")
      }
      let rowsPerPage = page / rowBytes
      let padded = (rows + rowsPerPage - 1) / rowsPerPage * rowsPerPage
      var memory: UnsafeMutableRawPointer?
      guard padded <= Int32.max,
        posix_memalign(&memory, page, padded * rowBytes) == 0, let memory
      else { throw GGUFError("Cannot allocate a page-aligned GGUF weight buffer.") }
      self.rows = rows
      columns = array.dim(1)
      alignedRows = padded
      dtype = array.dtype
      pointer = memory
      remaining = UnsafeMutableRawBufferPointer(start: memory, count: rows * rowBytes)
      memory.advanced(by: remaining.count).initializeMemory(
        as: UInt8.self,
        repeating: 0,
        count: (padded - rows) * rowBytes)
    }

    deinit { free(pointer) }

    func append(_ array: MLXArray) throws {
      guard array.nbytes <= remaining.count, array.dtype == dtype, array.dim(1) == columns
      else { throw GGUFError("Invalid GGUF output block.") }
      let length = withExtendedLifetime(array) {
        array.asData(access: .noCopyIfContiguous).data.copyBytes(to: remaining)
      }
      remaining = UnsafeMutableRawBufferPointer(rebasing: remaining.dropFirst(length))
    }

    func result() throws -> MLXArray {
      guard remaining.isEmpty else { throw GGUFError("Incomplete GGUF output blocks.") }
      // MLX retains the allocation until the last view releases its Metal buffer.
      let full = MLXArray(rawPointer: pointer, [alignedRows, columns], dtype: dtype) { [self] in
        withExtendedLifetime(self) { () }
      }
      return full[0..<rows]
    }
  }

}
